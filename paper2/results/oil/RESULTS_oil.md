# Paper #2 — oil benchmark (leakage-free, snv → PLS → model)

- 352 spectra, 55 physical samples, 1762 channels (600–3996 cm⁻¹).
- Target = Olive oil % (authentic fraction; RMSE/R² identical to adulterant-% error).
- Preprocessing = snv (selected on train CV, PLS proxy, R²=0.837).
- Group hold-out: train 252 / test 100 spectra (no shared sample).
- Detection threshold 96.5% (chosen on train CV).
- Tuning: 3-fold inner GroupKFold on train (equal light budget).

## Repeated group-CV on train (5×5 folds)

| Method   |   R2_mean |   R2_std |   MAE_mean |   RPD_mean |   F1_mean |   time_s |
|:---------|----------:|---------:|-----------:|-----------:|----------:|---------:|
| PLS      |    0.8547 |   0.0586 |      2.866 |      2.75  |    0.9309 |     0.03 |
| SVM      |    0.8227 |   0.0615 |      3.216 |      2.486 |    0.9011 |     0.01 |
| RF       |    0.8326 |   0.1002 |      3.016 |      2.666 |    0.8912 |     0.46 |
| MLP      |    0.8639 |   0.0479 |      2.756 |      2.814 |    0.9285 |     2.41 |
| CNN      |    0.8458 |   0.0724 |      2.885 |      2.731 |    0.9157 |    13.24 |
| KAN      |    0.8549 |   0.0606 |      2.74  |      2.765 |    0.927  |     5.68 |

## Unbiased hold-out test

| Method   |     R2 | R2_CI         |   RMSEP |   MAE |   RPD |     F1 |   Acc |   n_params |
|:---------|-------:|:--------------|--------:|------:|------:|-------:|------:|-----------:|
| PLS      | 0.8437 | [0.440,0.910] |   3.887 | 2.902 | 2.529 | 0.9873 |  0.98 |      14104 |
| SVM      | 0.8201 | [0.397,0.881] |   4.17  | 3.183 | 2.358 | 0.9693 |  0.95 |        nan |
| RF       | 0.84   | [0.478,0.911] |   3.933 | 2.994 | 2.5   | 0.956  |  0.93 |        nan |
| MLP      | 0.8455 | [0.412,0.914] |   3.864 | 2.772 | 2.544 | 0.962  |  0.94 |       2881 |
| CNN      | 0.8408 | [0.483,0.896] |   3.923 | 2.884 | 2.506 | 0.9689 |  0.95 |      43457 |
| KAN      | 0.8495 | [0.458,0.919] |   3.814 | 2.801 | 2.578 | 0.9811 |  0.97 |        580 |

## KAN vs baselines (Nadeau–Bengio corrected t-test + Holm, pooled CV folds)

| Comparison   |    diff |   p_corrected |   p_holm | sig_holm   |
|:-------------|--------:|--------------:|---------:|:-----------|
| KAN vs PLS   |  0.0002 |        0.9854 |   1      | False      |
| KAN vs SVM   |  0.0322 |        0.0053 |   0.0264 | True       |
| KAN vs RF    |  0.0223 |        0.3004 |   1      | False      |
| KAN vs MLP   | -0.009  |        0.2533 |   1      | False      |
| KAN vs CNN   |  0.0091 |        0.6127 |   1      | False      |

## Honest reading

- Leakage-free group split; equal light tuning; single stable KAN (one equation).
- Lead with quantification (R²/RMSEP/RPD); detection F1 may saturate (gross adulteration) — reported honestly. Where PLS wins (near-linear chemistry), it is stated.