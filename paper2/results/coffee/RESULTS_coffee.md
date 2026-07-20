# Paper #2 — coffee benchmark (leakage-free, snv → PLS → model)

- 405 spectra, 55 physical samples, 1762 channels (600–3996 cm⁻¹).
- Target = Coffee % (authentic fraction; RMSE/R² identical to adulterant-% error).
- Preprocessing = snv (selected on train CV, PLS proxy, R²=0.958).
- Group hold-out: train 294 / test 111 spectra (no shared sample).
- Detection threshold 95.5% (chosen on train CV).
- Tuning: 3-fold inner GroupKFold on train (equal light budget).

## Repeated group-CV on train (5×5 folds)

| Method   |   R2_mean |   R2_std |   MAE_mean |   RPD_mean |   F1_mean |   time_s |
|:---------|----------:|---------:|-----------:|-----------:|----------:|---------:|
| PLS      |    0.9679 |   0.0207 |      1.999 |      6.108 |    0.9875 |     0.03 |
| SVM      |    0.8446 |   0.1054 |      4.738 |      2.777 |    0.8029 |     0.01 |
| RF       |    0.9326 |   0.0456 |      2.873 |      4.25  |    0.9446 |     0.41 |
| MLP      |    0.9283 |   0.0359 |      3.272 |      4.019 |    0.9124 |     2.65 |
| CNN      |    0.9544 |   0.0401 |      2.289 |      5.432 |    0.9885 |    15.26 |
| KAN      |    0.9268 |   0.0472 |      2.991 |      4.194 |    0.9357 |     5.81 |

## Unbiased hold-out test

| Method   |     R2 | R2_CI         |   RMSEP |   MAE |   RPD |     F1 |    Acc |   n_params |
|:---------|-------:|:--------------|--------:|------:|------:|-------:|-------:|-----------:|
| PLS      | 0.9769 | [0.918,0.986] |   2.614 | 1.991 | 6.575 | 0.9744 | 0.964  |      14104 |
| SVM      | 0.9312 | [0.833,0.943] |   4.508 | 3.633 | 3.812 | 0.907  | 0.8559 |        nan |
| RF       | 0.9618 | [0.869,0.978] |   3.357 | 2.443 | 5.119 | 0.9677 | 0.955  |        nan |
| MLP      | 0.9576 | [0.858,0.970] |   3.536 | 2.833 | 4.859 | 0.9811 | 0.973  |      10369 |
| CNN      | 0.9793 | [0.927,0.987] |   2.473 | 1.867 | 6.947 | 0.9744 | 0.964  |      43457 |
| KAN      | 0.9678 | [0.873,0.982] |   3.082 | 2.27  | 5.575 | 0.9677 | 0.955  |       1060 |

## KAN vs baselines (Nadeau–Bengio corrected t-test + Holm, pooled CV folds)

| Comparison   |    diff |   p_corrected |   p_holm | sig_holm   |
|:-------------|--------:|--------------:|---------:|:-----------|
| KAN vs PLS   | -0.0411 |        0.0013 |   0.0067 | True       |
| KAN vs SVM   |  0.0822 |        0.0028 |   0.0113 | True       |
| KAN vs RF    | -0.0058 |        0.6449 |   1      | False      |
| KAN vs MLP   | -0.0015 |        0.8921 |   1      | False      |
| KAN vs CNN   | -0.0276 |        0.0246 |   0.0737 | False      |

## Honest reading

- Leakage-free group split; equal light tuning; single stable KAN (one equation).
- Lead with quantification (R²/RMSEP/RPD); detection F1 may saturate (gross adulteration) — reported honestly. Where PLS wins (near-linear chemistry), it is stated.