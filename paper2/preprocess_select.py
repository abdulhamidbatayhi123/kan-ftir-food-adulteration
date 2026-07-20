"""Per-food spectral-preprocessing selection on TRAIN only.

Different matrices need different preprocessing (Paper #1 used SNV for tahini but SG1 for mango).
Notably, the aqueous fruit-juice spectra have a strong sloping water baseline that SNV alone does not
remove, making every model unstable; a Savitzky-Golay derivative fixes it. We pick the method by a
fast PLS repeated-GroupKFold proxy on the training data (leakage-free, no test peeking), exactly the
way the detection threshold and hyperparameters are chosen."""
import numpy as np
from paper2.validate2 import repeated_group_cv

CANDIDATES = ("snv", "sg1", "snv+sg1", "msc")


def choose_preprocess(ds_train, candidates=CANDIDATES, n_components=12, seed=42,
                      repeats=3, n_splits=5):
    """Return (best_method, best_PLS_R2) by repeated GroupKFold on TRAIN using PLS as the proxy."""
    params = {"PLS": {"n_components": n_components}}
    best_p, best_r2 = candidates[0], -np.inf
    for prep in candidates:
        cv = repeated_group_cv(ds_train, ["PLS"], repeats=repeats, n_splits=n_splits,
                               preprocess=prep, n_components=n_components, seed=seed, params=params)
        r2 = float(np.mean(cv["PLS"]["R2_mean"]))
        if r2 > best_r2:
            best_r2, best_p = r2, prep
    return best_p, best_r2
