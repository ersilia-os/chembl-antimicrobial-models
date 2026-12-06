"""
Consensus scoring on the LazyQSAR reference scale.

Pure functions: no file I/O and no printing. Step 14 (scripts/14_consensus_scoring.py) reads and
writes the files; step 18b imports the same functions to apply the anchors it ships and to check
that they still match the weights it ships, so the pipeline and the shipped model cannot drift apart.

The raw consensus (since 2026-12-06; docs/2026-12-06_consensus_lift_logn.md). For compound i and
sub-model j with rank r_ij:

    w_ij  = lift_j * log10(1 + n_j) * sqrt(r_ij),     lift_j = ln(auprc_mean_j / baseline_auprc_mean_j) (>= LIFT_CLIP)
    raw_i = sum_j w_ij * r_ij / (sum_j w_ij + 1e-12)

lift is how much better than random the sub-model finds actives, log10(1 + n) weighs the evidence by
training-set size without letting one very large screen dominate, and sqrt(r) in the weight gives a
sub-model somewhat more say on the compounds it ranks high (a mild soft maximum). It replaced the mean of seven quality weights and
the cutoff ramp w7 used up to the 3.9.2 refresh. The unweighted consensus (plain mean) is unchanged.

The scale. A sub-model's `rank` is a position against a fixed library of 50,000 drug-like
molecules: rank 0.65 means "beats 99% of that library". The consensus is a weighted MEAN of several
such positions, which is not itself a position against anything. So we place it on the same scale
the same way: compute the consensus of the 50,000 reference molecules, read where it sits at the
reference's p50 / p90 / p99 / p99.9, and map those four values to 0.25 / 0.50 / 0.65 / 0.75.

The map (since LazyQSAR 3.9 in this repo): LazyQSAR's own smooth rank, `rank_from_reference`, with
the reference library's raw consensus (all 50,000 values) as the reference. A raw value is read as
its percentile against those values and passed through the monotone curve LazyQSAR uses for every
sub-model, which goes exactly through the four anchors without corners. No out-of-fold-actives
anchor (a consensus has none), so the top of the scale follows LazyQSAR's no-actives rule. Up to the
3.6 run the map was a piecewise-linear table from (raw 0 -> 0) through the anchors to (raw 1 -> 1):
it never used ranks below ~0.17 and piled the lower half of the library up just under 0.25. The
anchors, the cutoff and the order of molecules are the same under both maps.

The anchors and the decision rank are read from LazyQSAR, not copied, so the consensus scale is
the sub-models' scale by construction.
"""

import hashlib
import json

import numpy as np
from lazyqsar.utils.ranking import (
    DECISION_RANK,
    TAIL_ANCHORS,
    _smooth_scale,
    prepare_knots,
    rank_from_reference,
    reference_anchor_table,
)

from default import LIFT_CLIP

# Recorded in anchors.json and in the weights fingerprint, so anchors built with another formula are refused.
CONSENSUS_FORMULA = "lift*log10(1+n)*sqrt(r)"

ANCHOR_PERCENTILES = [float(q) for q, _ in TAIL_ANCHORS]   # [50, 90, 99, 99.9]
ANCHOR_RANKS       = [float(r) for _, r in TAIL_ANCHORS]   # [0.25, 0.50, 0.65, 0.75]

# Step 14, the README and the Hub model descriptions all say "rank 0.65 = beats 99% of drug-like
# chemistry". If a later LazyQSAR release moves the scale, stop here instead of silently publishing
# a different meaning under the same words.
if DECISION_RANK != 0.65 or ANCHOR_PERCENTILES != [50.0, 90.0, 99.0, 99.9] \
        or ANCHOR_RANKS != [0.25, 0.50, 0.65, 0.75]:
    raise ImportError(
        f"LazyQSAR's reference scale changed (TAIL_ANCHORS={TAIL_ANCHORS}, DECISION_RANK={DECISION_RANK}). "
        "The consensus text and thresholds in this repo assume 50/90/99/99.9 -> 0.25/0.50/0.65/0.75; "
        "review them before running step 14."
    )


# ---------------------------------------------------------------------------------------------
# The consensus itself
# ---------------------------------------------------------------------------------------------

def model_lift(auprc_mean, baseline_auprc_mean) -> np.ndarray:
    """AUPRC lift per sub-model: ln(auprc_mean / baseline_auprc_mean), clipped below at LIFT_CLIP.

    Computed from the report columns as stored (4 decimals) and not rounded, so step 14 and the
    shipped consensus.py, which read the same columns, get identical weights.
    """
    ratio = np.asarray(auprc_mean, dtype=float) / np.asarray(baseline_auprc_mean, dtype=float)
    return np.maximum(np.log(ratio), LIFT_CLIP)


def model_weights(auprc_mean, baseline_auprc_mean, n_compounds) -> np.ndarray:
    """Model-level part of the consensus weight: lift * log10(1 + n_compounds), one value per sub-model."""
    return model_lift(auprc_mean, baseline_auprc_mean) * np.log10(1.0 + np.asarray(n_compounds, dtype=float))


def weighted_consensus(ranks: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Raw consensus of the sub-models' ranks, one value per molecule.

    ranks : (n_molecules, n_models)   each model's rank for each molecule
    a     : (n_models,)               model_weights() of each model (lift * log10(1 + n))

    w[i, m]      = a[m] * sqrt(ranks[i, m])
    consensus[i] = sum_m(w[i, m] * ranks[i, m]) / (sum_m(w[i, m]) + 1e-12)

    The 1e-12 only guards 0/0: a molecule ranked 0 by every model gets 0.
    """
    w = np.asarray(a, dtype=float)[np.newaxis, :] * np.sqrt(ranks)
    return (w * ranks).sum(axis=1) / (w.sum(axis=1) + 1e-12)


def plain_consensus(ranks: np.ndarray) -> np.ndarray:
    """Unweighted consensus: the plain mean of the sub-models' ranks (no quality weights, no w7)."""
    return ranks.mean(axis=1)


# ---------------------------------------------------------------------------------------------
# Anchoring on the reference library
# ---------------------------------------------------------------------------------------------

def anchor_values(raw_reference: np.ndarray) -> np.ndarray:
    """The raw consensus at the reference's p50 / p90 / p99 / p99.9, read the way LazyQSAR reads
    them (inverse interpolation of the tie-aware ECDF)."""
    vals, midranks = prepare_knots(raw_reference)
    return np.array([np.interp(q / 100.0, midranks, vals) for q in ANCHOR_PERCENTILES])


def build_smooth_reference(raw_reference: np.ndarray):
    """The reference for the smooth map: all of the reference library's raw consensus values,
    prepared the way LazyQSAR prepares a sub-model's knots (sorted, tie-aware ECDF).

    LazyQSAR falls back to the piecewise-linear table, silently, when a reference is too small to
    carry the smooth curve. That would put this consensus back on the old scale, so it is an error
    here (it cannot happen with 50,000 molecules).
    """
    prepared = prepare_knots(np.sort(np.asarray(raw_reference, dtype=float)))
    if _smooth_scale(prepared, None) is None:
        raise ValueError(f"LazyQSAR cannot build its smooth rank curve on these {len(raw_reference):,} "
                         "reference values and would fall back to the piecewise-linear table.")
    return prepared


def to_rank(raw: np.ndarray, prepared) -> np.ndarray:
    """Place raw consensus values on the rank scale with LazyQSAR's smooth map (no actives anchor)."""
    return np.clip(rank_from_reference(np.asarray(raw, dtype=float), prepared=prepared), 0.0, 1.0)


def check_order(raw: np.ndarray, rank: np.ndarray, label: str) -> None:
    """Stop unless `rank` orders the molecules exactly as `raw` does (so Spearman is exactly 1).

    Checked on the unrounded values: sorted by raw, the rank never decreases, and two different raw
    values never get the same rank (no new ties). Writing 6 decimals to the CSVs can still merge a
    few near-equal values; that is rounding, not a change of order.
    """
    order = np.argsort(raw, kind="stable")
    r, k = np.asarray(raw)[order], np.asarray(rank)[order]
    dr, dk = np.diff(r), np.diff(k)
    n_down = int((dk < 0).sum())
    n_tied = int(((dr > 0) & (dk <= 0)).sum())
    if n_down or n_tied:
        raise AssertionError(f"{label}: the rank does not keep the order of the raw consensus "
                             f"({n_down} inversions, {n_tied} new ties)")


def build_anchor_table(raw_reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LEGACY (the 3.6 straight-line map; step 18b still uses it until it ships the smooth map).

    The piecewise-linear map (x = raw consensus, y = rank) for one set of models.

    Built by LazyQSAR's own `reference_anchor_table`: (0, 0), the four reference anchors, (1, 1).
    With no actives anchor, the table runs straight from the last reference anchor to (1, 1).
    Anchors that fall on the same value are collapsed (keeping the higher rank) so x is strictly
    increasing and the map stays monotone.
    """
    prepared = prepare_knots(raw_reference)
    x, y, _ = reference_anchor_table(prepared=prepared, anchor_high=None)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def apply_anchor_table(raw: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Place raw consensus values on the rank scale. Monotone, so the order of molecules is unchanged."""
    return np.clip(np.interp(raw, x, y), 0.0, 1.0)


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """Resampling indices for `anchor_standard_errors`: n_boot draws of n molecules with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n), dtype=np.int32)


def anchor_standard_errors(raw_reference: np.ndarray, boot_idx: np.ndarray, chunk: int = 50) -> np.ndarray:
    """How much each of the four anchors would wobble with a different draw of reference molecules.

    The standard deviation of the anchors over the resamples in `boot_idx`. Diagnostic only: it
    never changes a score. The resamples use plain percentiles, which differ from LazyQSAR's
    tie-aware reading only in the last decimals; the spread is what is wanted here.
    """
    out = []
    for start in range(0, len(boot_idx), chunk):
        sample = raw_reference[boot_idx[start:start + chunk]]
        out.append(np.percentile(sample, ANCHOR_PERCENTILES, axis=1).T)
    return np.concatenate(out).std(axis=0, ddof=1)


# ---------------------------------------------------------------------------------------------
# Fingerprints: detect anchors that no longer match the weights they were built with
# ---------------------------------------------------------------------------------------------

def weights_fingerprint(models, input_cols, inputs, lift_clip=LIFT_CLIP) -> str:
    """SHA-256 of everything the consensus weights depend on.

    models     : the sub-models, in order
    input_cols : CONSENSUS_WEIGHT_INPUTS (default.py)
    inputs     : (n_models, len(input_cols)) their values, as read from the reports

    Anchors describe the consensus of ONE set of models under ONE set of weights. If a model is
    retrained, or 10a is re-run with different values, the anchors are stale. Step 14 stores this
    in the anchors JSON; step 18b recomputes it from the reports.csv it is about to ship and
    refuses to ship on a mismatch.
    """
    payload = {
        "formula": CONSENSUS_FORMULA,
        "models": list(models),
        "input_cols": list(input_cols),
        "inputs": [[float(v) for v in row] for row in np.asarray(inputs, dtype=float)],
        "lift_clip": float(lift_clip),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def file_sha256(path: str, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()
