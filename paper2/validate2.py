"""Repeated stratified GroupKFold: run the tested `kanfood.validate.run_group_cv` across several
shuffles (seed+r) and pool the per-fold metrics. Gives a robust distribution for CIs and paired
significance tests at modest n, while every fold remains leakage-free (preprocessing + PLS fit on
train fold only, inside run_group_cv)."""
from kanfood.validate import run_group_cv

_METRICS = ["R2_mean", "MAE_mean", "RPD_mean", "F1", "Acc", "time_s"]


def repeated_group_cv(ds, model_names, repeats=5, n_splits=5, preprocess="snv",
                      n_components=12, seed=42, fast=False, threshold=95.0, params=None):
    pooled = {m: {k: [] for k in _METRICS} for m in model_names}
    for r in range(repeats):
        cv = run_group_cv(ds, model_names, n_splits=n_splits, preprocess=preprocess,
                          n_components=n_components, seed=seed + r, fast=fast,
                          threshold=threshold, params=params)
        for m in model_names:
            for k in _METRICS:
                pooled[m][k].extend(cv[m][k])
    return pooled
