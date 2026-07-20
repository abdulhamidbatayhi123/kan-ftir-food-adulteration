# kan-ftir-food-adulteration — interpretable KANs for FTIR food-adulteration analysis

Reference implementation and **open datasets** for the paper

> *An interpretable Kolmogorov–Arnold network for FTIR detection and quantification of adulteration
> across diverse food matrices* (submitted to **Foods**, MDPI).

This repository benchmarks a **Kolmogorov–Arnold network (KAN)**, used as an *interpretable glass-box*
model, against standard chemometric and machine-learning baselines (PLS, support-vector regression,
random forest, a multilayer perceptron and a 1-D CNN) on three self-collected ATR–FTIR datasets, and
reads the trained KAN out as a **closed-form symbolic equation** with chemically meaningful per-feature
response curves.

**Everything needed to reproduce the paper — the raw spectra and the full analysis pipeline — is
released openly** (code under the MIT License; data under CC-BY-4.0) for complete transparency.

## The three datasets (all released here)

| Food matrix | Adulterant | Chemistry | Spectra | Physical samples |
|-------------|-----------|-----------|:-------:|:----------------:|
| Olive oil | Sunflower oil | lipid-in-lipid (subtle) | ~350 | 55 |
| Roasted coffee | Malt flour | roasted carbohydrate | ~400 | 55 |
| Orange juice | Apple juice | aqueous sugar–acid (hardest) | ~400 | 55 |

All spectra were recorded on a Bruker Tensor 27 FTIR spectrometer with an ATR accessory
(4 cm⁻¹ resolution, 4000–600 cm⁻¹, 16 scans). See [`data/foods/README.md`](data/foods/README.md) for
the full data dictionary, including the per-scan composition labels and the physical-sample identifier
scheme used for leakage-free grouping.

## Honest summary of results

The KAN **matches/ties the strongest models while staying interpretable and by far the most compact**
— it does *not* dominate on accuracy, and we say so. Every model received a **comparable,
equal-budget hyperparameter search**; confidence intervals come from a **cluster (group) bootstrap**;
model comparisons use the **Nadeau–Bengio corrected resampled t-test with Holm correction**.

| Food | Regime | KAN CV R² | Where it lands (Holm-corrected) | KAN params | Symbolic eq. R² |
|------|--------|:---------:|---------------------------------|:----------:|:---------------:|
| Coffee | near-linear | 0.93 | PLS best (0.97); KAN ties RF/MLP/CNN, beats SVR | **1060** | 0.97 |
| Olive oil | subtle | 0.86 | ties PLS (0.86) and MLP (0.86, best); beats SVR | **580** | 0.83 |
| Fruit juice | aqueous (hardest) | 0.69 | ties PLS/SVR/RF/MLP; beats the collapsing CNN | **820** | 0.47 |

- The KAN is **never the weakest** model and is the **smallest** on every matrix (580–1060 parameters
  vs. thousands for the neural baselines).
- Uniquely, it yields a **closed-form symbolic equation** whose variables map to recognised vibrational
  bands, and its intrinsic feature importances agree with post-hoc SHAP (Spearman ρ = 0.86–0.90).
- Where the chemistry is linear (coffee), **PLS wins** — reported honestly. On fruit juice the MLP is
  numerically strongest, and the FTIR limit of detection is high for every model.

All validation is **leakage-free**: spectra are split by physical sample (grouped), so replicate scans
of one blend are never divided across train and test.

## Install

```bash
python -m pip install -r requirements.txt          # or requirements-lock.txt for the exact paper versions
```

Key dependencies: numpy, scipy, scikit-learn, pandas, torch, pykan, matplotlib, seaborn, shap.

## Reproduce the paper

```bash
# Windows PowerShell — set once for clean UTF-8 output and OpenMP coexistence:
#   $env:PYTHONIOENCODING="utf-8"; $env:KMP_DUPLICATE_LIB_OK="TRUE"

python -m pytest paper2/tests -q                     # test suite

python -m paper2.run_food oil                        # leakage-free benchmark  -> paper2/results/oil/
python -m paper2.interpret_food oil                  # symbolic equation + LOD + figures
python -m paper2.shap_compare oil                    # intrinsic-vs-SHAP importance
#   ... repeat for  coffee  and  juice

python -m paper2.robustness                           # 10-split hold-out stability
python -m paper2.synthesis                            # cross-matrix table + figure
```

Outputs land in `paper2/results/{oil,coffee,juice,summary}/`. All runs use a fixed random seed (42);
preprocessing and PLS compression are fitted on the training folds only.

## Layout

| Path | Purpose |
|------|---------|
| `kanfood/` | the shared, leakage-free pipeline engine (loaders, splits, preprocessing, models, metrics, statistics) |
| `paper2/loaders.py`, `paper2/parsers.py` | dataset loaders and the physical-sample group keys for the three foods |
| `paper2/run_food.py` | end-to-end grouped-CV + hold-out benchmark per food |
| `paper2/interpret_food.py` | symbolic equation, IUPAC LOD, response-curve and chemistry figures |
| `paper2/shap_compare.py`, `paper2/robustness.py`, `paper2/synthesis.py` | SHAP agreement, split-stability, cross-matrix synthesis |
| `paper2/tests/` | unit tests, including leakage-free grouping checks |
| `data/foods/` | the three ATR–FTIR datasets (CC-BY-4.0) + data dictionary |

## Reproducibility notes

- **Leakage-free by construction:** every split groups by physical sample (`paper2/parsers.py`); the
  test suite asserts that no physical sample straddles train and test.
- **Equal-budget tuning:** the hyperparameter grids in `kanfood/tune.py` give every model a comparable
  search, so no model is favoured.
- **Honest statistics:** cluster-bootstrap confidence intervals and Nadeau–Bengio + Holm corrected
  model comparisons (`kanfood/metrics.py`).

## Citation

If you use this code or the datasets, please cite the paper (forthcoming) and this repository — see
[`CITATION.cff`](CITATION.cff).

## License

- **Code:** MIT — see [`LICENSE`](LICENSE).
- **Datasets** (`data/foods/`): Creative Commons Attribution 4.0 (CC-BY-4.0) — see
  [`LICENSE-DATA`](LICENSE-DATA).
