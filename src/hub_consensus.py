"""Weighted consensus across the LazyQSAR sub-models of this model, on the rank scale.

Shipped to every Ersilia Hub model as model/framework/code/consensus.py. Stand-alone on purpose
(numpy, pandas and lazyqsar, which the model already needs: it runs inside the Hub model, outside
the repository that makes it). Step 18b of chembl-antimicrobial-models copies this file, bakes in the
SHA-256 of the pathogen's calibration file (model/checkpoints/consensus_knots.npy, also shipped), and
checks the result; the same formulas live in that repository's src/consensus.py (step 14).

Each sub-model's rank (predict_type="rank") is the position of a molecule against a fixed reference
library of 50,000 drug-like molecules: 0.65 means "scores higher than 99% of that library". A weighted
mean of such positions is not a position against anything, so it is placed on the same scale here:
step 14 computed the same weighted mean on the 50,000 reference molecules and saved those values
(consensus_knots.npy). A raw consensus is placed on the rank scale with LazyQSAR's own smooth rank,
rank_from_reference, against those values: exactly how every sub-model's rank is built. The reference's
p50 / p90 / p99 / p99.9 land on 0.25 / 0.50 / 0.65 / 0.75, the curve has no corners between them, and
the order of molecules is kept. So consensus_score reads like a sub-model's rank: 0.65 is the
recommended threshold, and about 1% of generic drug-like chemistry reaches it.

The weights (per compound i and sub-model j, with rank r_ij):
- lift_j = ln(auprc_mean_j / baseline_auprc_mean_j), clipped below at 0.01: how much better than
  random the sub-model finds actives. From reports.csv.
- log10(1 + n_j), n_j = n_compounds_j (training-set size): the weight of the evidence, growing slowly
  so that one very large screen does not dominate. From reports.csv.
- sqrt(r_ij): a sub-model has somewhat more say on the compounds it ranks high.
  w_ij = lift_j * log10(1 + n_j) * sqrt(r_ij); the raw consensus is sum_j(w_ij * r_ij) / sum_j(w_ij).

NaN policy: if any sub-model returns NaN for a compound, that compound's consensus_score is NaN (no
weighting, no averaging). The per-sub-model columns keep the real ranks where prediction succeeded
and NaN where it did not.
"""

import hashlib
import os

import numpy as np
import pandas as pd
from lazyqsar.utils.ranking import rank_from_reference

_LIFT_CLIP = 0.01  # lower bound of the AUPRC lift; must equal LIFT_CLIP of the pipeline (checked by step 18b)
_KNOTS_FILE = "consensus_knots.npy"  # in model/checkpoints/: the reference library's raw consensus, sorted
_KNOTS_SHA256 = None  # baked by step 18b: SHA-256 of that file, so a mismatched file cannot be used


def model_weights(reports, model_names):
    """lift * log10(1 + n_compounds) for each sub-model, read from reports.csv (indexed by model_name)."""
    rows = reports.loc[list(model_names)]
    ratio = rows["auprc_mean"].to_numpy(dtype=float) / rows["baseline_auprc_mean"].to_numpy(dtype=float)
    lift = np.maximum(np.log(ratio), _LIFT_CLIP)
    return lift * np.log10(1.0 + rows["n_compounds"].to_numpy(dtype=float))


def weighted_mean(ranks, a):
    """Raw consensus of a (n, M) matrix of ranks without NaN, one value per row.

    a: (M,) model weights (lift * log10(1 + n)). Per compound the weight of sub-model j is a_j * sqrt(r_ij),
    so raw = sum_j(a_j * r_ij**1.5) / (sum_j(a_j * sqrt(r_ij)) + 1e-12); the 1e-12 only guards 0/0.
    """
    w = a[np.newaxis, :] * np.sqrt(ranks)
    return (w * ranks).sum(axis=1) / (w.sum(axis=1) + 1e-12)


def load_knots(checkpoints_dir):
    """The calibration of this model's consensus, checked against the SHA-256 baked in by step 18b."""
    if _KNOTS_SHA256 is None:
        raise RuntimeError("consensus.py has no calibration baked in (step 18b fills it in).")
    path = os.path.join(checkpoints_dir, _KNOTS_FILE)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != _KNOTS_SHA256:
        raise RuntimeError(f"{path} is not the calibration this consensus.py was built with (SHA-256 mismatch).")
    return np.load(path, allow_pickle=False)


def to_rank_scale(raw, knots):
    """Place raw consensus values on the rank scale: LazyQSAR's smooth rank against the knots (monotone)."""
    return np.clip(rank_from_reference(np.asarray(raw, dtype=float), knots=knots), 0.0, 1.0)


def compute_consensus(R, cols_ordered, model_names, checkpoints_dir):
    """Build the model's output matrix.

    Args:
        R:               (n, K) rank matrix returned by lqsar_predict.
        cols_ordered:    list of K column names matching R's columns (also from lqsar_predict).
        model_names:     canonical sub-model order for this pathogen (length M, M <= K).
        checkpoints_dir: path to model/checkpoints/ (must contain reports.csv and consensus_knots.npy).

    Returns:
        results: (n, 1+M) float array, rounded to 4 decimals.
                 results[:, 0] is the consensus score on the rank scale.
                 results[:, 1:] is the per-sub-model rank reordered to match model_names.
        header:  ["consensus_score", *model_names].
    """
    name_to_idx = {c: i for i, c in enumerate(cols_ordered)}
    ranks = R[:, [name_to_idx[m] for m in model_names]].astype(float)

    # Single sub-model: the consensus would only be a copy of the sole rank. Skip it and emit only
    # the sub-model column.
    if len(model_names) == 1:
        return np.round(ranks, 4), list(model_names)

    knots = load_knots(checkpoints_dir)

    reports = pd.read_csv(os.path.join(checkpoints_dir, "reports.csv")).set_index("model_name")
    a = model_weights(reports, model_names)

    # Compounds with any NaN rank get consensus = NaN; the rest go through the weighting and the
    # rank scale. Splitting like this keeps the NaN policy explicit and avoids invalid-value warnings.
    nan_rows = np.isnan(ranks).any(axis=1)
    consensus = np.full(ranks.shape[0], np.nan)
    if (~nan_rows).any():
        raw = weighted_mean(ranks[~nan_rows], a)
        consensus[~nan_rows] = to_rank_scale(raw, knots)

    results = np.round(np.column_stack([consensus, ranks]), 4)
    header = ["consensus_score", *model_names]
    return results, header
