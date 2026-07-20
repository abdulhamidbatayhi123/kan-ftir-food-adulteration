# Paper #2 — juice benchmark (leakage-free, sg1 → PLS → model)

- 413 spectra, 55 physical samples, 1762 channels (600–3996 cm⁻¹).
- Target = Orange juice % (authentic fraction; RMSE/R² identical to adulterant-% error).
- Preprocessing = sg1 (selected on train CV, PLS proxy, R²=0.696).
- Group hold-out: train 300 / test 113 spectra (no shared sample).
- Detection threshold 89.0% (chosen on train CV).
- Tuning: 3-fold inner GroupKFold on train (equal light budget).

## Repeated group-CV on train (5×5 folds)

| Method   |   R2_mean |   R2_std |   MAE_mean |   RPD_mean |   F1_mean |   time_s |
|:---------|----------:|---------:|-----------:|-----------:|----------:|---------:|
| PLS      |    0.7384 |   0.1887 |      6.238 |      2.15  |    0.9134 |     0.03 |
| SVM      |    0.7081 |   0.2397 |      6.698 |      2.054 |    0.8953 |     0.01 |
| RF       |    0.3956 |   0.9795 |      8.095 |      1.748 |    0.8824 |     0.41 |
| MLP      |    0.7743 |   0.1876 |      5.439 |      2.443 |    0.9223 |     2.71 |
| CNN      |    0.372  |   0.5331 |      8.839 |      1.484 |    0.9031 |    15.86 |
| KAN      |    0.6862 |   0.3726 |      6.056 |      2.142 |    0.8913 |     5.59 |

## Unbiased hold-out test

| Method   |     R2 | R2_CI          |   RMSEP |   MAE |   RPD |     F1 |    Acc |   n_params |
|:---------|-------:|:---------------|--------:|------:|------:|-------:|-------:|-----------:|
| PLS      | 0.6635 | [0.287,0.768]  |   9.997 | 8.357 | 1.724 | 0.8304 | 0.7434 |      14104 |
| SVM      | 0.6633 | [0.282,0.758]  |  10     | 8.615 | 1.723 | 0.8182 | 0.7168 |        nan |
| RF       | 0.7255 | [0.416,0.788]  |   9.029 | 6.799 | 1.909 | 0.882  | 0.8319 |        nan |
| MLP      | 0.7604 | [0.486,0.811]  |   8.436 | 7.227 | 2.043 | 0.8944 | 0.8496 |       2881 |
| CNN      | 0.7164 | [0.221,0.790]  |   9.179 | 7.367 | 1.878 | 0.8961 | 0.8584 |      43457 |
| KAN      | 0.4753 | [-0.210,0.762] |  12.483 | 9.51  | 1.381 | 0.8023 | 0.6991 |        820 |

## KAN vs baselines (Nadeau–Bengio corrected t-test + Holm, pooled CV folds)

| Comparison   |    diff |   p_corrected |   p_holm | sig_holm   |
|:-------------|--------:|--------------:|---------:|:-----------|
| KAN vs PLS   | -0.0522 |        0.3809 |   0.7617 | False      |
| KAN vs SVM   | -0.0219 |        0.6263 |   0.7617 | False      |
| KAN vs RF    |  0.2906 |        0.1316 |   0.5263 | False      |
| KAN vs MLP   | -0.0881 |        0.166  |   0.5263 | False      |
| KAN vs CNN   |  0.3143 |        0.0013 |   0.0067 | True       |

## Honest reading

- Leakage-free group split; equal light tuning; single stable KAN (one equation).
- Lead with quantification (R²/RMSEP/RPD); detection F1 may saturate (gross adulteration) — reported honestly. Where PLS wins (near-linear chemistry), it is stated.