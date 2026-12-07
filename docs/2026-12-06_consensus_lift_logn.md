# Consensus weights: lift × log n × √rank (decision of 6 December 2026)

## Decision

From 6 December 2026, the consensus of every pathogen model weighs its sub-models as follows. For compound *i* and sub-model *j*, with rank *r_ij* (the sub-model's position against the 50,000-molecule LazyQSAR reference library):

```
w_ij  = lift_j · log10(1 + n_j) · √r_ij
raw_i = Σ_j w_ij · r_ij / (Σ_j w_ij + 1e-12)        ( = Σ_j a_j r_ij^1.5 / Σ_j a_j √r_ij,  a_j = lift_j · log10(1 + n_j) )
```

| Symbol | Meaning | Source |
|---|---|---|
| r_ij | sub-model rank, 0–1 | step 12 (`rank` predict type) |
| lift_j | ln(auprc_mean / baseline_auprc_mean), clipped below at 0.01 | `10_reports.csv` |
| n_j | `n_compounds`, the training-set size (the log base cancels in the weighted mean) | `10_reports.csv` |

The raw consensus is then placed on the rank scale exactly as before. Step 14 uses LazyQSAR's `rank_from_reference` against the raw consensus of the 50,000 reference molecules, so the reference's p50 / p90 / p99 / p99.9 map to 0.25 / 0.50 / 0.65 / 0.75. The decision rank is still 0.65.

**What it replaces.** The mean of seven model-level quality weights (`w1`–`w6`, `w_screen`) and a per-compound ramp `w7`. `w7` was 0 at or below the decision cutoff, rising to 1 at rank 1. The factor √*r* in the new weight takes over the role of `w7` smoothly. The unweighted consensus (plain mean of the ranks) is unchanged.

**What did not change.** The sub-models, their checkpoints and their ranks, and the calibration of the consensus. The roll-out therefore needs no retraining or re-prediction. Steps 14 onwards are re-run on the existing step-12 rank files.

## Why this formula

- **lift (AUPRC lift):** how much better than random the sub-model finds actives, which is a measure of accuracy. The log base cancels in the weighted mean.
- **log10(1 + n):** the weight of the evidence. More training data gives more weight, but the logarithm grows slowly, so one very large screen cannot dominate. A square root (√n) was tried first: it gave a single PubChem screen 78% of the model-level weight for *E. coli* and 65% for *S. aureus*, so their consensus was almost a copy of that one screen. With log10(1 + n) these shares are 39% and 26%.
- **√r in the weight:** a sub-model gets somewhat more say on the compounds it ranks high. A low rank from one assay series can simply mean the compound is outside that series' chemistry, while a high rank is evidence. This makes the consensus a mild soft maximum: Σ a·r^1.5 / Σ a·√r ≥ Σ a·r / Σ a. The rank itself (weight ∝ r, a stronger soft maximum) was tried first; √r was adopted because it improved the consensus scoring further in testing.

## Outcome

The new weighting improves the consensus scoring: the consensus follows the most informative sub-models more closely, in particular those with a higher AUPRC lift and more training data, while no single sub-model dominates and the smaller sub-models keep a say. The formula keeps to combinations of the sub-models' ranks, with no learned weights. The calibration is the same as before, so a score of 0.65 still means "better than 99% of drug-like chemistry".

## Roll-out

1. Steps 10a, 14, 14b, 16a, 16b and 17 are re-run locally.
2. The 15 Hub models (`ersilia-os/eosXXXX`) are refreshed through steps 18b and 19 and reset to `v1.0.0` (step 20 `--reset`).
3. The isaura precalculations are rewritten under `v1`, with only `consensus_score` recomputed from the stored sub-model ranks.

The state before the change is kept locally in `tmp/2026-12-06_pre_consensus_redesign/`.
