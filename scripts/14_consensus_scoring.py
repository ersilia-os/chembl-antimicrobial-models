"""
Step 14 — Consensus scoring of DrugBank compounds per pathogen, anchored on the reference library.

A sub-model's rank is a position against the 50,000 drug-like molecules of the LazyQSAR reference
library: rank 0.65 means "beats 99% of that library". The consensus is a weighted mean of several
such positions, which is not itself a position against anything, so it is placed on the same scale
the same way:

  1. consensus of the 50,000 REFERENCE molecules   (output/12_reference/rank/{pathogen}.csv)
  2. consensus of the DrugBank compounds           (output/12_drugbank/rank/{pathogen}.csv)
     Both use the same function and the same weights (decided 2026-12-06, see
     docs/2026-12-06_consensus_lift_logn.md): for model m and compound i,
       weight = lift_m * log10(1 + n_m) * sqrt(rank_im),   lift_m = ln(auprc_mean / baseline_auprc_mean) (>= 0.01),
       n_m = n_compounds, all from output/10_reports/10_reports.csv;
       consensus = sum_m(rank * weight) / (sum_m(weight) + 1e-12).
     Up to the 3.9.2 refresh the weight was the mean of seven quality weights (w1..w6, w_screen)
     and a per-compound cutoff ramp w7; only this step changed, the map below did not.
  3. map the raw consensus to the rank scale with LazyQSAR's smooth rank (`rank_from_reference`),
     using all 50,000 raw reference values as the reference: a value is read as its percentile
     against them and passed through the corner-free curve that sends the reference's p50 / p90 /
     p99 / p99.9 to 0.25 / 0.50 / 0.65 / 0.75, exactly as every sub-model's rank is built. No
     actives anchor (a consensus has none), so the top follows LazyQSAR's no-actives rule.
  4. push each DrugBank compound's consensus through that map; the reference molecules are pushed
     through it too, so their consensus is written next to DrugBank's

The result reads like a sub-model's rank: consensus_rank >= 0.65 means "beats 99% of drug-like
chemistry", so the cutoff keeps its meaning and about 1% of generic chemistry passes it by
construction. The order of compounds is untouched: every column is checked, before rounding, to
order the molecules exactly as its raw consensus does (Spearman exactly 1, no new ties).

Up to the 3.6 run step 3 was a piecewise-linear table from (raw 0 -> 0) through the anchors to
(raw 1 -> 1). Raw consensus never comes near 0, so ranks below ~0.17 were never used and the lower
half of the reference piled up just under 0.25. The same anchors, cutoff and hits under both maps;
anchors.json records, per column, how far the smooth map moves the values from that table.

Every column has its own anchors, because each averages a different set of models: the full
consensus and each leave-one-out consensus (all models except one), weighted and unweighted.

Outputs, one folder per pathogen: output/14_consensus/{pathogen}/
  drugbank_raw.csv                smiles | consensus_raw | consensus_raw_without_{model} ...
  drugbank_rank.csv               smiles | consensus_rank | consensus_rank_without_{model} ...
  drugbank_unweighted_raw.csv     the same from the plain mean of the ranks (no quality weights)
  drugbank_unweighted_rank.csv
  reference_raw.csv, reference_rank.csv, reference_unweighted_raw.csv, reference_unweighted_rank.csv
                                  the same four files for the 50,000 reference molecules. These are
                                  the molecules the anchors were built from, so about 1% of
                                  reference_rank is at or above 0.65 by construction: the files show
                                  the distribution the scale is defined on, not an independent test.
  anchors.json                    per column: the raw consensus at the four anchors, their bootstrap
                                  standard error (diagnostic only), the hits at the cutoff and the
                                  change from the old straight-line map; plus each model's weight
                                  inputs (auprc_mean, baseline_auprc_mean, n_compounds), its lift and
                                  lift * log10(1 + n), and a fingerprint of the models and inputs it was
                                  built with. The map's reference
                                  is the column's own reference consensus (reference_raw*.csv
                                  holds it, rounded to 6 decimals), so it is not repeated here.
  consensus_knots.npy             the map's reference for the full weighted consensus, unrounded
                                  (the 50,000 reference values, sorted, float64; ~390 KB). Its
                                  SHA-256 is in anchors.json. Step 18b ships this file to the Hub
                                  model, whose consensus.py maps through it with the same LazyQSAR
                                  function, so the Hub reproduces consensus_rank exactly.

Fails (exit code 1) if a pathogen with two or more retained models is skipped for missing inputs,
so a partial run cannot pass unnoticed.

Usage:
    python scripts/14_consensus_scoring.py
    python scripts/14_consensus_scoring.py --pathogen ecoli
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT      = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
sys.path.append(os.path.join(ROOT, "..", "src"))

# LazyQSAR reads these when it is imported (where the reference bundle is cached); the same
# redirection as steps 08, 09 and 12. Step 14 never downloads anything.
os.environ["HOME"] = os.path.join(REPO_ROOT, "output", "08_weights")
os.environ["LAZYQSAR_HOME"] = os.path.join(REPO_ROOT, "output", "08_weights", ".lazyqsar")
os.environ.setdefault("LAZYQSAR_REFERENCE_OFFLINE", "1")

import lazyqsar  # noqa: E402
from lazyqsar.reference import identity  # noqa: E402
from lazyqsar.reference.manifest import manifest_sha256  # noqa: E402
from lazyqsar.utils.ranking import DECISION_RANK  # noqa: E402

import consensus as cs  # noqa: E402  (src/consensus.py)
from default import CONSENSUS_WEIGHT_INPUTS, LIFT_CLIP, RANDOM_SEED  # noqa: E402

DEFAULT_DRUGBANK_DIR  = os.path.join(REPO_ROOT, "output", "12_drugbank")
DEFAULT_REFERENCE_DIR = os.path.join(REPO_ROOT, "output", "12_reference")
DEFAULT_OUT_DIR       = os.path.join(REPO_ROOT, "output", "14_consensus")
REPORTS_PATH          = os.path.join(REPO_ROOT, "output", "10_reports", "10_reports.csv")

N_BOOTSTRAP = 200      # resamples of the reference for the anchor standard errors (diagnostic only)
DECIMALS    = 6        # decimals written to the CSVs; the hit counts use the same rounded values
SHARE_TOL   = 0.001    # the reference share at rank >= cutoff must be 1% +/- this (a self-check)
KNOTS_FILE  = "consensus_knots.npy"   # same name in the Hub model's checkpoints (src/hub_consensus.py)


def at_cutoff(rank: np.ndarray) -> np.ndarray:
    """True where a rank reaches the decision cutoff, judged on the value as written to the CSV.

    A rank of 0.6499996 is written as 0.650000, so whoever reads the CSV sees a hit; counting on
    the unrounded value would make the console and anchors.json disagree with the files by one.
    """
    return np.round(rank, DECIMALS) >= DECISION_RANK


def load_inputs(pathogen: str, drugbank_dir: str, reference_dir: str, reports: pd.DataFrame):
    """Read and validate everything one pathogen needs.

    Returns (inputs, None), or (None, reason) when an input file is missing. Anything wrong with
    files that DO exist raises: a consensus built on mismatched inputs is silently wrong.
    """
    src_db  = os.path.join(drugbank_dir,  "rank", f"{pathogen}.csv")
    src_ref = os.path.join(reference_dir, "rank", f"{pathogen}.csv")
    missing = [p for p in (src_db, src_ref) if not os.path.isfile(p)]
    if missing:
        return None, "missing input: " + ", ".join(missing)

    df_db, df_ref = pd.read_csv(src_db), pd.read_csv(src_ref)
    models     = [c for c in df_db.columns  if c != "smiles"]
    ref_models = [c for c in df_ref.columns if c != "smiles"]
    if models != ref_models:
        raise ValueError(f"[{pathogen}] the DrugBank and reference files score different models "
                         f"(or in a different order): {models} vs {ref_models}")

    in_reports = reports[reports["pathogen"] == pathogen].set_index("model_name")
    if set(models) != set(in_reports.index):
        raise ValueError(
            f"[{pathogen}] the rank files and 10_reports.csv list different models. Only in the files: "
            f"{sorted(set(models) - set(in_reports.index))}; only in the reports: "
            f"{sorted(set(in_reports.index) - set(models))}. Re-run 10a, then steps 12a and 12b.")

    for label, df in (("DrugBank", df_db), ("reference", df_ref)):
        nan = df[models].isna().sum()
        if nan.any():
            raise ValueError(f"[{pathogen}] NaN predictions in the {label} file: {nan[nan > 0].to_dict()}")
        lo, hi = df[models].to_numpy().min(), df[models].to_numpy().max()
        if lo < -1e-6 or hi > 1.0 + 1e-6:
            raise ValueError(f"[{pathogen}] the {label} file is not on the [0,1] rank scale "
                             f"(min={lo:.3f}, max={hi:.3f}); step 14 needs the 'rank' predict type.")

    n_ref = identity.default_n()
    ref_smiles = pd.read_csv(identity.reference_dir() / identity.smiles_filename())["smiles"]
    if len(df_ref) != n_ref or df_ref["smiles"].tolist() != ref_smiles.tolist():
        raise ValueError(f"[{pathogen}] the reference file is not the {n_ref:,} molecules of the cached "
                         f"reference library ({identity.REFERENCE_ID}), in the same order: the anchors "
                         "would describe the wrong molecules.")

    weight_inputs = in_reports.loc[models, CONSENSUS_WEIGHT_INPUTS].to_numpy(dtype=float)
    if np.isnan(weight_inputs).any():
        raise ValueError(f"[{pathogen}] missing {CONSENSUS_WEIGHT_INPUTS} in 10_reports.csv")
    if (weight_inputs <= 0).any():
        raise ValueError(f"[{pathogen}] non-positive {CONSENSUS_WEIGHT_INPUTS} in 10_reports.csv")
    a = cs.model_weights(*weight_inputs.T)

    return {
        "models": models, "smiles": df_db["smiles"], "reference_smiles": df_ref["smiles"],
        "drugbank": df_db[models].to_numpy(dtype=float),
        "reference": df_ref[models].to_numpy(dtype=float),
        "weight_inputs": weight_inputs, "a": a, "reference_file": src_ref,
    }, None


def score_variant(inp: dict, weighted: bool, boot_idx: np.ndarray):
    """The full consensus and every leave-one-out consensus, for one variant (weighted or not).

    Returns (columns, tables). `columns[dataset]["raw" | "rank"]` holds the consensus columns of that
    dataset ("drugbank" or "reference") on the raw and on the rank scale; `tables` holds the anchor
    diagnostics of each column. Reference and DrugBank go through the same function, so the map
    describes exactly the scores it is applied to.
    """
    models, m = inp["models"], len(inp["models"])
    subsets = [("full", list(range(m)))] + [
        (model, [j for j in range(m) if j != i]) for i, model in enumerate(models)
    ]

    def consensus(ranks: np.ndarray, idx: list) -> np.ndarray:
        if weighted:
            return cs.weighted_consensus(ranks[:, idx], inp["a"][idx])
        return cs.plain_consensus(ranks[:, idx])

    columns = {d: {"raw": {}, "rank": {}} for d in ("drugbank", "reference")}
    tables = {"full": None, "without": {}}
    for name, idx in subsets:
        ref_raw = consensus(inp["reference"], idx)
        db_raw  = consensus(inp["drugbank"], idx)
        prepared = cs.build_smooth_reference(ref_raw)

        ref_rank = cs.to_rank(ref_raw, prepared)
        share = float(at_cutoff(ref_rank).mean())
        if abs(share - 0.01) > SHARE_TOL:
            raise AssertionError(f"anchor self-check failed for '{name}': {share:.4%} of the reference "
                                 f"is at or above rank {DECISION_RANK}, expected 1%")
        rank = cs.to_rank(db_raw, prepared)
        label = f"{'weighted' if weighted else 'unweighted'} '{name}'"
        cs.check_order(ref_raw, ref_rank, f"{label}, reference")
        cs.check_order(db_raw,  rank,     f"{label}, DrugBank")

        # Diagnostic only: the 3.6 straight-line map on the same raw values (same anchors).
        x_old, y_old = cs.build_anchor_table(ref_raw)
        ref_old = cs.apply_anchor_table(ref_raw, x_old, y_old)
        db_old  = cs.apply_anchor_table(db_raw,  x_old, y_old)

        suffix = "" if name == "full" else f"_without_{name}"
        for dataset, raw_values, rank_values in (("drugbank", db_raw, rank), ("reference", ref_raw, ref_rank)):
            columns[dataset]["raw"][f"consensus_raw{suffix}"]   = raw_values
            columns[dataset]["rank"][f"consensus_rank{suffix}"] = rank_values
        table = {
            "anchors_raw": cs.anchor_values(ref_raw).tolist(),
            "anchors_se":  cs.anchor_standard_errors(ref_raw, boot_idx).tolist(),
            "reference_share_at_anchors": [float((np.round(ref_rank, DECIMALS) >= r).mean()) for r in cs.ANCHOR_RANKS],
            "reference_share_at_cutoff": share,
            "drugbank_hits_at_cutoff": int(at_cutoff(rank).sum()),
            "vs_straight_line": {
                "drugbank_hits_at_cutoff": int(at_cutoff(db_old).sum()),
                "reference_max_abs_change": float(np.abs(ref_rank - ref_old).max()),
                "reference_median_abs_change": float(np.median(np.abs(ref_rank - ref_old))),
                "drugbank_max_abs_change": float(np.abs(rank - db_old).max()),
                "drugbank_median_abs_change": float(np.median(np.abs(rank - db_old))),
            },
        }
        if name == "full":
            tables["full"] = table
        else:
            tables["without"][name] = table
    return columns, tables


def run(pathogen: str, drugbank_dir: str, reference_dir: str, reports: pd.DataFrame, out_dir: str):
    """One pathogen end to end. Returns (status, message); status is 'ok', 'skip' or 'missing'."""
    n_models = int((reports["pathogen"] == pathogen).sum())
    if n_models < 2:
        return "skip", f"{n_models} retained model(s): a consensus needs at least 2"

    inp, reason = load_inputs(pathogen, drugbank_dir, reference_dir, reports)
    if inp is None:
        return "missing", reason

    models = inp["models"]
    boot_idx = cs.bootstrap_indices(len(inp["reference"]), N_BOOTSTRAP, RANDOM_SEED)
    cols_w,  tables_w  = score_variant(inp, True,  boot_idx)
    cols_uw, tables_uw = score_variant(inp, False, boot_idx)

    folder = os.path.join(out_dir, pathogen)
    os.makedirs(folder, exist_ok=True)
    smiles = {"drugbank": inp["smiles"], "reference": inp["reference_smiles"]}
    for dataset in ("drugbank", "reference"):
        for prefix, cols in ((dataset, cols_w[dataset]), (f"{dataset}_unweighted", cols_uw[dataset])):
            for scale in ("raw", "rank"):
                pd.DataFrame({"smiles": smiles[dataset], **cols[scale]}).round(DECIMALS).to_csv(
                    os.path.join(folder, f"{prefix}_{scale}.csv"), index=False)

    # The map of the full weighted consensus, unrounded, for the Hub model (step 18b ships it).
    knots = np.sort(np.asarray(cols_w["reference"]["raw"]["consensus_raw"], dtype=np.float64))
    knots_path = os.path.join(folder, KNOTS_FILE)
    np.save(knots_path, knots, allow_pickle=False)

    anchors = {
        "pathogen": pathogen,
        "created_by": "scripts/14_consensus_scoring.py",
        "lazyqsar_version": lazyqsar.__version__,
        "reference": {
            "id": identity.REFERENCE_ID, "n": identity.default_n(), "manifest_sha256": manifest_sha256(),
            "rank_file_sha256": cs.file_sha256(inp["reference_file"]),
        },
        "scale": {
            "percentiles": cs.ANCHOR_PERCENTILES, "ranks": cs.ANCHOR_RANKS, "decision_rank": DECISION_RANK,
            "map": "lazyqsar.utils.ranking.rank_from_reference (smooth, no actives anchor)",
            "knots": "the column's own reference consensus_raw, all values, unrounded",
            "n_knots": identity.default_n(),
            "knots_file": {"name": KNOTS_FILE, "column": "weighted full", "n": len(knots),
                           "sha256": cs.file_sha256(knots_path)},
        },
        "models": models,
        "weights": {
            "formula": cs.CONSENSUS_FORMULA,
            "definition": "w = lift * log10(1 + n_compounds) * sqrt(rank); lift = max(ln(auprc_mean / baseline_auprc_mean), lift_clip)",
            "lift_clip": LIFT_CLIP,
            "models": {
                m: {**{c: float(v) for c, v in zip(CONSENSUS_WEIGHT_INPUTS, inp["weight_inputs"][i])},
                    "lift": float(cs.model_lift(*inp["weight_inputs"][i, :2])), "lift_log_n": float(inp["a"][i])}
                for i, m in enumerate(models)
            },
        },
        "weights_fingerprint": cs.weights_fingerprint(models, CONSENSUS_WEIGHT_INPUTS, inp["weight_inputs"]),
        "weighted": tables_w, "unweighted": tables_uw,
    }
    with open(os.path.join(folder, "anchors.json"), "w") as f:
        json.dump(anchors, f, indent=1)

    full, a_raw, a_se = tables_w["full"], tables_w["full"]["anchors_raw"], tables_w["full"]["anchors_se"]
    n_db = len(inp["smiles"])
    return "ok", (
        f"{len(models)} models | {n_db:,} DrugBank compounds\n"
        f"      reference anchors (raw -> rank): "
        + "  ".join(f"p{q:g}={v:.3f}±{se:.3f}" for q, v, se in zip(cs.ANCHOR_PERCENTILES, a_raw, a_se)) + "\n"
        f"      DrugBank at consensus_rank >= {DECISION_RANK}: {full['drugbank_hits_at_cutoff']:,} "
        f"({100 * full['drugbank_hits_at_cutoff'] / n_db:.2f}%)  "
        f"[reference: {100 * full['reference_share_at_cutoff']:.2f}%]\n"
        f"      vs the 3.6 straight-line map: DrugBank hits {full['vs_straight_line']['drugbank_hits_at_cutoff']:,}; "
        f"reference |change| median {full['vs_straight_line']['reference_median_abs_change']:.3f}, "
        f"max {full['vs_straight_line']['reference_max_abs_change']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--pathogen",              default=None)
    parser.add_argument("--input_dir_drugbank",    default=DEFAULT_DRUGBANK_DIR)
    parser.add_argument("--input_dir_reference",   default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--output_dir",            default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    reports   = pd.read_csv(REPORTS_PATH)
    pathogens = [args.pathogen] if args.pathogen else list(dict.fromkeys(reports["pathogen"]))

    done, skipped, missing = [], [], []
    for pathogen in pathogens:
        status, message = run(pathogen, args.input_dir_drugbank, args.input_dir_reference, reports, args.output_dir)
        print(f"[{pathogen}] {status.upper() if status != 'ok' else 'ok'}: {message}")
        {"ok": done, "skip": skipped, "missing": missing}[status].append(pathogen)

    print(f"\n{len(done)} pathogen(s) scored; {len(skipped)} skipped (fewer than 2 models); "
          f"{len(missing)} missing inputs -> {args.output_dir}")
    if missing:
        print("Missing inputs for: " + ", ".join(missing) + "\n(steps 12a and 12b must finish for them first)")
        sys.exit(1)


if __name__ == "__main__":
    main()
