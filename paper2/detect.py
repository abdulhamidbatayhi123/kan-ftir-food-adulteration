"""Detection threshold on the AUTHENTIC fraction, selected on TRAIN CV only (never the test set),
using the PLS baseline — generalises kanfood.run_experiment._choose_threshold. A sample is flagged
adulterated when predicted authentic% < threshold."""
import numpy as np
from kanfood.split import stratified_group_kfold
from kanfood.preprocess import Preprocessor
from kanfood.models import build_model
from kanfood.metrics import classification_from_tahini, classification_metrics


def choose_threshold(ds_train, preprocess="snv", seed=42, lo=85.0, hi=100.5, step=0.5):
    folds = stratified_group_kfold(ds_train.groups, ds_train.tagsis, n_splits=3, seed=seed)
    cached = []
    for tr, va in folds:
        pp = Preprocessor(preprocess).fit(ds_train.X[tr])
        Sp_tr, Sp_va = pp.transform(ds_train.X[tr]), pp.transform(ds_train.X[va])
        m = build_model("PLS", Sp_tr.shape[1], ds_train.y.shape[1], seed=seed)
        m.fit(Sp_tr, ds_train.y[tr])
        cached.append((m.predict(Sp_va)[:, 0], ds_train.tagsis[va]))
    best_t, best_f1 = hi - 1.0, -1.0
    for t in np.arange(lo, hi, step):
        f1s = [classification_metrics(tg, classification_from_tahini(pt, t))["F1"] for pt, tg in cached]
        if np.mean(f1s) > best_f1:
            best_f1, best_t = float(np.mean(f1s)), float(t)
    return best_t
