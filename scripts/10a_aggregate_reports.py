"""
Step 10a — Aggregate per-dataset CV reports into a single summarised file.

Iterates over datasets from 07_datasets/07_datasets_metadata.csv, validates that all
N_FOLDS folds are present, and applies a mean AUROC ≥ MIN_AUROC filter. A dataset that is
trainable but has no report, a report whose folds are not exactly 0..N_FOLDS-1, or a NaN mean
AUROC stops the script with an error: it means a training run failed or is unfinished, and it
must not turn into a silent discard. Writes to output/10_reports/:
  - 10_reports.csv          — one row per retained dataset with aggregated metrics, the
                              consensus weight, and the model's screening_auc and
                              sensitivity_at_cutoff (LazyQSAR >= 3.6 out-of-fold diagnostics,
                              reported only).
  - 10_discarded_models.csv — datasets dropped: mean AUROC below the threshold, or untrainable
                              (a class with fewer than N_FOLDS members, so step 09 skipped it)

Model files are keyed by the dataset `name` (unique per pathogen), so reports/models are
found directly with no positional recomputation.

Each row of 10_discarded_models.csv also carries a compound-overlap breakdown against that
pathogen's ACCEPTED (retained) datasets: compounds, actives (bin=1 count), lost (present
nowhere else), %_lost (lost / size of the accepted chemical space, i.e. how much this dataset
would grow it), ambiguous (accepted datasets already disagree amongst themselves), concordant
(accepted label agrees with the discarded dataset's own label), conflict (accepted label
disagrees). Invariant: lost + ambiguous + concordant + conflict == compounds.

Consensus weight (decided 2026-12-06, docs/2026-12-06_consensus_lift_logn.md), per dataset:
  lift                   — ln(auprc_mean / baseline_auprc_mean), clipped below at LIFT_CLIP (0.01):
                           how much better than random the model finds actives
  consensus_weight       — lift * log10(1 + n_compounds): the model-level part of the consensus
                           weight. Step 14 multiplies it by the square root of each compound's rank (w = lift * log10(1 + n) * sqrt(r)).
  consensus_weight_share — consensus_weight rescaled within each pathogen to sum to 100
Both are computed with src/consensus.py, the same functions step 14 and the Hub model use. They
replace the seven quality weights w1–w6, w_screen and their mean final_weight, which the consensus
used up to the 3.9.2 refresh.

--pathogens restricts the run to the given pathogen codes (e.g. while other pathogens are still
training). Weights are computed per dataset and shared out within each pathogen, so a pathogen's
rows are identical whether it is aggregated alone or with the rest. Both output files then hold
only those pathogens; run again without the option, once every model is trained, to rewrite them
in full.

Usage:
    python scripts/10a_aggregate_reports.py
    python scripts/10a_aggregate_reports.py --pathogens abaumannii ecoli
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT      = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
sys.path.append(os.path.join(ROOT, "..", "src"))

from default import (  # noqa: E402
    COL_BIN,
    COL_INCHIKEY,
    DESCRIPTORS,
    MIN_AUROC,
    N_FOLDS,
)

# src/consensus.py imports LazyQSAR, which reads these when it is imported (where the reference
# bundle is cached): the same redirection as steps 08, 09, 12 and 14. Nothing is downloaded here.
os.environ["HOME"] = os.path.join(REPO_ROOT, "output", "08_weights")
os.environ["LAZYQSAR_HOME"] = os.path.join(REPO_ROOT, "output", "08_weights", ".lazyqsar")
os.environ.setdefault("LAZYQSAR_REFERENCE_OFFLINE", "1")

import consensus as cs  # src/consensus.py

METADATA_PATH  = os.path.join(REPO_ROOT, "output", "07_datasets", "07_datasets_metadata.csv")
DATASETS_DIR   = os.path.join(REPO_ROOT, "output", "07_datasets")
REPORTS_DIR    = os.path.join(REPO_ROOT, "output", "09_reports")
MODELS_DIR     = os.path.join(REPO_ROOT, "output", "09_models")
OUT_DIR        = os.path.join(REPO_ROOT, "output", "10_reports")
OUT_PATH       = os.path.join(OUT_DIR, "10_reports.csv")
DISCARDED_PATH = os.path.join(OUT_DIR, "10_discarded_models.csv")
os.makedirs(OUT_DIR, exist_ok=True)


def _dir_size_mb(path: str) -> float:
    total = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, files in os.walk(path)
        for f in files
    )
    return round(total / 1e6, 3)


def _load_ik_bins(pathogen: str, name: str) -> pd.DataFrame:
    path = os.path.join(DATASETS_DIR, pathogen, f"{name}.csv")
    return pd.read_csv(path, usecols=[COL_INCHIKEY, COL_BIN])


def _accepted_space(pathogen: str, accepted_names: list) -> dict:
    """inchikey -> set of bins seen across all ACCEPTED (retained) datasets of a pathogen."""
    space = defaultdict(set)
    for name in accepted_names:
        df = _load_ik_bins(pathogen, name)
        for ik, b in zip(df[COL_INCHIKEY], df[COL_BIN]):
            space[ik].add(int(b))
    return space


def _overlap_stats(pathogen: str, name: str, space: dict) -> dict:
    """Compound-overlap accounting for one discarded dataset against its pathogen's accepted space.

    lost + ambiguous + concordant + conflict == compounds. `ambiguous` covers compounds where the
    accepted datasets already disagree amongst themselves (both a 0 and a 1), independent of what
    the discarded dataset itself says. `%_lost` is lost as a fraction of the accepted space's own
    size (how much the discarded dataset would grow the pathogen's known chemical space), not of
    the discarded dataset's own compound count."""
    df = _load_ik_bins(pathogen, name)
    compounds = len(df)
    actives = int(df[COL_BIN].sum())
    lost = ambiguous = concordant = conflict = 0
    for ik, b in zip(df[COL_INCHIKEY], df[COL_BIN]):
        other = space.get(ik)
        if other is None:
            lost += 1
        elif len(other) > 1:
            ambiguous += 1
        elif other == {int(b)}:
            concordant += 1
        else:
            conflict += 1
    n_accepted_compounds = len(space)
    pct_lost = round(100 * lost / n_accepted_compounds, 4) if n_accepted_compounds else np.nan
    return {
        "compounds": compounds, "actives": actives, "lost": lost, "%_lost": pct_lost,
        "ambiguous": ambiguous, "concordant": concordant, "conflict": conflict,
    }


def _load_model_meta(model_dir: str, pathogen: str, name: str) -> dict:
    """The model's metadata.json, which every retained dataset must have.

    A report is written when cross-validation ends, before the final fit, so a dataset can
    have one without a model. The cutoff and the screening AUC are read from the model, so
    there is nothing to fall back to: stop instead of writing blanks.
    """
    meta_path = os.path.join(model_dir, "metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"{pathogen}/{name}: no model at {meta_path} (the final fit has not finished?)"
        )
    with open(meta_path) as f:
        meta = json.load(f)
    screening_auc = (meta.get("oof_diagnostics") or {}).get("screening_auc")
    if screening_auc is None or not np.isfinite(screening_auc):
        raise ValueError(
            f"{pathogen}/{name}: no screening_auc in {meta_path} (needs a LazyClassifierQSAR "
            f"model fitted with LazyQSAR >= 3.6)."
        )
    return meta


def aggregate(df: pd.DataFrame, pathogen: str, name: str, mrow) -> dict:
    model_name = name  # model files are keyed by the dataset name

    model_dir = os.path.join(MODELS_DIR, pathogen, model_name)
    model_meta = _load_model_meta(model_dir, pathogen, name)
    decision_cutoff_rank = round(model_meta["decision_cutoff_rank"], 4)
    portfolio = ";".join(sorted(p.upper() for p in model_meta.get("portfolio", [])))
    # LazyQSAR >= 3.6 out-of-fold diagnostics against the fixed reference library
    diag = model_meta["oof_diagnostics"]
    screening_auc = round(float(diag["screening_auc"]), 4)
    sensitivity_at_cutoff = round(float(diag.get("sensitivity_at_cutoff", np.nan)), 4)
    model_size_total_mb = _dir_size_mb(model_dir)

    _an = getattr(mrow, "added_negatives", 0)
    _ad = getattr(mrow, "added_decoys", 0)
    added_negatives = 0 if pd.isna(_an) else int(_an)   # pd.isna handles NaN/None (nan is truthy)
    added_decoys    = 0 if pd.isna(_ad) else int(_ad)

    row = {"pathogen": pathogen, "name": name, "model_name": model_name}
    row["n_compounds"]      = int(df["compounds_test"].sum())
    row["n_positives"]      = int(df["positives_test"].sum())
    row["n_added_negatives"] = added_negatives
    row["n_added_decoys"]    = added_decoys

    for col in ("auroc", "auprc", "baseline_auprc", "bedroc", "baseline_bedroc"):
        row[f"{col}_mean"] = round(df[col].mean(), 4)
        row[f"{col}_std"]  = round(df[col].std(), 4)

    # From the 4-decimal columns just written, exactly as step 14 and the Hub read them.
    row["lift"] = round(float(cs.model_lift(row["auprc_mean"], row["baseline_auprc_mean"])), 4)
    row["consensus_weight"] = round(float(cs.model_weights(
        row["auprc_mean"], row["baseline_auprc_mean"], row["n_compounds"])), 4)

    row["decision_cutoff_rank"]    = decision_cutoff_rank
    row["screening_auc"]           = screening_auc
    row["sensitivity_at_cutoff"]   = sensitivity_at_cutoff
    row["portfolio"]               = portfolio
    row["model_size_total_mb"]  = model_size_total_mb

    for desc in DESCRIPTORS:
        col  = f"oof_auc_{desc}"
        vals = df[col].dropna()
        row[f"{col}_mean"] = round(vals.mean(), 4) if not vals.empty else np.nan
        row[f"{col}_std"]  = round(vals.std(),  4) if not vals.empty else np.nan

    return row


def _type_rank(mrow) -> int:
    """Display order within a pathogen: ChEMBL DR pool, SP pool, DR catch-all, SP catch-all,
    then PubChem merged, PubChem single."""
    if mrow.source == "pubchem":
        return 4 if bool(getattr(mrow, "is_merged", False)) else 5
    cat = 0 if mrow.label == "DR" else 1
    tier = 0 if getattr(mrow, "assay_type", "") == "pool" else 2
    return tier + cat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate per-dataset CV reports (step 10a).")
    parser.add_argument(
        "--pathogens", nargs="+", metavar="CODE",
        help="aggregate only these pathogens (default: all). Both output files then hold only them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta_df = pd.read_csv(METADATA_PATH)
    if args.pathogens:
        known = set(meta_df["pathogen"])
        unknown = sorted(set(args.pathogens) - known)
        if unknown:
            raise ValueError(f"--pathogens: unknown code(s) {unknown}; known: {sorted(known)}")
        meta_df = meta_df[meta_df["pathogen"].isin(args.pathogens)].reset_index(drop=True)
        print(
            f"--pathogens: aggregating {len(set(args.pathogens))} of {len(known)} pathogens "
            f"({', '.join(sorted(set(args.pathogens)))}); the output files hold only these. "
            "Re-run without --pathogens once every model is trained."
        )
    n_total = len(meta_df)
    records = []
    discarded = []

    for i, mrow in enumerate(meta_df.itertuples(), start=1):
        pathogen, name = mrow.pathogen, str(mrow.name)
        prefix = f"[{i}/{n_total}]"

        report_path = os.path.join(REPORTS_DIR, pathogen, f"{name}.csv")
        if not os.path.exists(report_path):
            # No report: distinguish "untrainable" (step 09's CV guard skipped it because the
            # minority class < N_FOLDS — e.g. all-inactive pools kept only to enlarge the
            # negative pool) from a genuinely missing/failed training run.
            n_pos = int(mrow.positives)
            n_neg = int(mrow.final_compounds) - n_pos
            if min(n_pos, n_neg) >= N_FOLDS:
                raise FileNotFoundError(
                    f"{pathogen}/{name}: no CV report at {report_path}, but the dataset is trainable "
                    f"({n_pos} actives, {n_neg} inactives): its training run is missing or failed. "
                    "Re-run step 09 for it before aggregating."
                )
            reason = f"untrainable: min class {min(n_pos, n_neg)} < {N_FOLDS} folds"
            print(f"{prefix} [WARN] {pathogen}/{name}: {reason}")
            discarded.append({"pathogen": pathogen, "name": name, "mean_auroc": np.nan, "reason": reason})
            continue

        df = pd.read_csv(report_path)
        if sorted(df["fold"].tolist()) != list(range(N_FOLDS)):
            raise ValueError(
                f"{pathogen}/{name}: expected folds {list(range(N_FOLDS))} in {report_path}, "
                f"found {sorted(df['fold'].tolist())}: the CV is incomplete or the file is corrupt."
            )
        raw_mean_auroc = df["auroc"].mean()
        if not np.isfinite(raw_mean_auroc):
            # NaN < MIN_AUROC is False, so without this check the dataset would be retained with NaN weights.
            raise ValueError(f"{pathogen}/{name}: the mean CV AUROC is {raw_mean_auroc} in {report_path}.")
        mean_auroc = round(raw_mean_auroc, 4)
        if mean_auroc < MIN_AUROC:
            reason = f"mean AUROC {mean_auroc:.3f} < {MIN_AUROC}"
            print(f"{prefix} [SKIP] {pathogen}/{name}: {reason}, discarding")
            discarded.append({"pathogen": pathogen, "name": name, "mean_auroc": mean_auroc, "reason": reason})
            continue

        rec = aggregate(df, pathogen, name, mrow)
        rec["_type_rank"] = _type_rank(mrow)
        rec["_orig_compounds"] = int(mrow.compounds)
        records.append(rec)
        print(f"{prefix} {pathogen}/{name} processed!")

    disc_df = pd.DataFrame(discarded, columns=["pathogen", "name", "mean_auroc", "reason"])

    if len(disc_df):
        accepted_by_pathogen = defaultdict(list)
        for rec in records:
            accepted_by_pathogen[rec["pathogen"]].append(rec["name"])

        space_cache = {}
        overlap_rows = []
        for pathogen, name in zip(disc_df["pathogen"], disc_df["name"]):
            if pathogen not in space_cache:
                space_cache[pathogen] = _accepted_space(pathogen, accepted_by_pathogen.get(pathogen, []))
            overlap_rows.append(_overlap_stats(pathogen, name, space_cache[pathogen]))
        disc_df = pd.concat([disc_df.reset_index(drop=True), pd.DataFrame(overlap_rows)], axis=1)

    disc_df.to_csv(DISCARDED_PATH, index=False)
    print(f"{len(disc_df)} discarded models → {DISCARDED_PATH}")
    if len(disc_df):
        for kind, n in disc_df["reason"].str.split(":").str[0].str.split(" <").str[0].value_counts().items():
            print(f"    {n}× {kind}")

    if not records:
        print("No completed datasets found.")
        return

    out = pd.DataFrame(records)
    out = out.sort_values(
        ["pathogen", "_type_rank", "_orig_compounds"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    pathogen_totals = out.groupby("pathogen")["consensus_weight"].transform("sum")
    share = np.where(pathogen_totals > 0, out["consensus_weight"] / pathogen_totals * 100, 0.0)
    out.insert(out.columns.get_loc("consensus_weight") + 1, "consensus_weight_share", np.round(share, 4))

    out = out.drop(columns=["_type_rank", "_orig_compounds"])
    out.to_csv(OUT_PATH, index=False)
    print(f"{len(records)}/{n_total} datasets → {OUT_PATH}")


if __name__ == "__main__":
    main()
