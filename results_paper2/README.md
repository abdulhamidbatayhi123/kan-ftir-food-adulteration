# Peer-review revision — additional analyses (round 1)

Analyses added in response to the reviewers of *Foods* manuscript foods-4481855.

Everything here runs on the same pipeline as the published results: `paper2/loaders.py` for the
data, the published group hold-out (seed 42, 30 %), the per-matrix preprocessing, and the per-matrix
tuned hyperparameters. Preprocessing and the PLS projection are refitted inside every training fold,
so no split leaks replicate scans. All scripts use fixed seeds and reproduce the tables below.

## Scripts

| Script | Produces | Reviewer comment |
|---|---|---|
| `paper2_rerun_lobo.py` | `lobo_fixed_raw.csv`, `lobo_fixed_summary.csv` | R1-C5 leave-one-brand-out |
| `paper2_rerun_stability.py` | `stability_*.csv`, `symbolic_cost.csv` | R1-C6 explanation stability |
| `paper2_rerun_ablation.py` | `ablation_fixed.csv`, `matched_mlp_fixed.csv`, `kan_params.csv` | R1-C7 ablations, parameter-matched MLP |
| `paper2_rerun_lod_ci.py` | `lod_ci_fixed.csv` | R3-C8 LOD/LOQ confidence intervals |
| `paper2_p59_sensitivity.py` | `p59_sensitivity.csv` | sensitivity of the fruit-juice results to the disputed p59 composition entry |
| `paper2_figs_diagrams.py` | methodology and validation diagrams | R2-C2, R1-C4 |
| `paper2_figs_results.py` | all result figures | R1-C5/C6/C7, R3-C5, R3-C6 |
| `build_revised_manuscript.py` | the revised manuscript `.docx` | — |

Run from the repository root with the analysis environment active.

## Results

**Leave-one-brand-out** (`lobo_fixed_summary.csv`). Train on four brands, test on the fifth; three
random seeds per fold. Brand-level extrapolation is much harder than the sample-grouped validation
used for the headline results, for every model. On olive oil and coffee the KAN matches PLS and the
MLP on four of five brands and collapses on the fifth, seed-dependently (olive-oil brand 5: R² =
0.165 / 0.325 / −4.01). On fruit juice no model transfers; brand 4 is negative for all of them, and
PLS is the weakest on average.

**LOD/LOQ confidence intervals** (`lod_ci_fixed.csv`). Same estimator as the published Table 3
(IUPAC 3σ, LOD = 3.3 σ/S on the hold-out predicted-versus-reference regression), cluster-bootstrapped
over whole physical samples, 2000 resamples. Point estimates reproduce the published table exactly.
All six olive-oil intervals overlap, so no model is distinguishable there; the fruit-juice KAN
interval (22.7–79.7 %) overlaps every other model's.

**Ablations** (`ablation_fixed.csv`). Single grouped five-fold on the training partition — read as
change relative to its own baseline, not against the published Table 2. Spline grid size dominates
(G = 20 is catastrophic on all three matrices). Hidden width is close to irrelevant. Sparsification
λ has a narrow usable range: λ = 10⁻² is slightly better than the published 10⁻³ everywhere, and
λ = 10⁻¹ destroys the model. Each per-matrix preprocessing selection is confirmed.

**Parameter-matched MLP** (`matched_mlp_fixed.csv`, `kan_params.csv`). The published KAN has
580 / 1060 / 820 trainable parameters; matched single-hidden-layer perceptrons (widths 48 / 53 / 51,
giving 577 / 1061 / 817) reach equivalent accuracy. Parameter efficiency is therefore not the KAN's
advantage — the closed-form equation is.

**Explanation stability** (`stability_*.csv`). Ten random seeds, five CV folds and four preprocessing
choices. Symbolic-equation hold-out R² is 0.834–0.864 (olive oil), 0.961–0.977 (coffee) and
0.468–0.747 (fruit juice); the value quoted in the manuscript for fruit juice sits at the lower bound
of that range. Mean pairwise top-3 overlap of the intrinsic importance ranking is 0.77 / 0.71 / 1.00
across seeds. Pruning does not select a stable sparse variable subset.

**Cost of interpretability** (`symbolic_cost.csv`). Symbolic conversion cost no accuracy on any
matrix; averaged over seeds it slightly improved held-out R² and, on fruit juice, halved the
run-to-run spread.

**p59 sensitivity** (`p59_sensitivity.csv`). The fruit-juice spreadsheet records sample p59 as 65 %
orange juice; the sample-coding scheme followed by the other 54 samples implies 55 %, and 55 % is
what the analysis uses (see `JUICE_CORRECTIONS` in `paper2/loaders.py`). Repeating the fruit-juice
benchmark with the entry left at 65 % changes the grouped cross-validated R2 by 0.004 (PLS), 0.007
(MLP) and 0.026 (KAN), all far inside the fold-to-fold standard deviations of 0.09-0.23. The raw
spreadsheet is released unaltered.
