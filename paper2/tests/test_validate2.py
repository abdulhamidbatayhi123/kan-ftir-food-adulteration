from paper2.validate2 import repeated_group_cv
from paper2.loaders import load_coffee


def test_pooled_fold_count_equals_repeats_times_splits():
    ds = load_coffee()
    params = {"KAN": {"width_hidden": (3,), "grid": 5, "n_components": 8}}
    cv = repeated_group_cv(ds, ["PLS", "KAN"], repeats=2, n_splits=3,
                           preprocess="snv", n_components=12, seed=0, fast=True, params=params)
    for m in ("PLS", "KAN"):
        assert len(cv[m]["R2_mean"]) == 6        # 2 repeats x 3 folds
        assert len(cv[m]["F1"]) == 6
