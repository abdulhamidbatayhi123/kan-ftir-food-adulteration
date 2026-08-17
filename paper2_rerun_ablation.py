"""R1-C7: KAN ablations + parameter-matched MLP, under the PAPER's pipeline.

Everything here uses paper2/loaders.py, the paper's group hold-out (seed 42, 30%), the paper's
per-food preprocessing and per-food tuned PLS compression, and stratified GroupKFold on the TRAIN
split. Preprocessing and PLS are refitted inside every training fold -> no leakage.

Writes results_paper2/ablation_fixed.csv, matched_mlp_fixed.csv, kan_params.csv
"""
import sys, os, json, time
import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"C:\kan")
sys.path.insert(0, r"C:\kan")
os.environ.setdefault("KAN2_DIR", r"C:\Users\abdulhamid batayhi\Desktop\kan2")

from sklearn.metrics import r2_score
from kanfood.data import SpectralDataset
from kanfood.split import group_holdout_split, stratified_group_kfold
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.models import KANModel, MLPModel
from paper2.loaders import load_oil, load_coffee, load_juice

OUT = "results_paper2"
SEED = 42
LABEL = {"oil": "Olive oil", "coffee": "Coffee", "juice": "Fruit juice"}
# per-food preprocessing and KAN PLS-compression exactly as reported in <food>_meta.json
FOODS = {"oil": (load_oil, "snv", 8), "coffee": (load_coffee, "snv", 16), "juice": (load_juice, "sg1", 12)}

# Baseline = the published KAN: width (3,), grid 5, spline order k=3, lamb 1e-3.
ABLATIONS = [
    ("Baseline (G=5, k=3, w=3, lambda=1e-3)", {}),
    ("Grid G=3",  {"grid": 3}),
    ("Grid G=10", {"grid": 10}),
    ("Grid G=20", {"grid": 20}),
    ("Spline order k=2", {"k": 2}),
    ("Spline order k=4", {"k": 4}),
    ("Hidden width w=2", {"width_hidden": (2,)}),
    ("Hidden width w=4", {"width_hidden": (4,)}),
    ("Hidden width w=5", {"width_hidden": (5,)}),
    ("Sparsification lambda=0",    {"lamb": 0.0}),
    ("Sparsification lambda=1e-2", {"lamb": 0.01}),
    ("Sparsification lambda=1e-1", {"lamb": 0.1}),
]
# R1-C7 also asks about preprocessing choice; run it as its own block so the label is unambiguous.
PREPROCS = ["snv", "sg1", "snv+sg1", "msc"]


def subset(ds, idx):
    return SpectralDataset(ds.X[idx], ds.y[idx], ds.groups[idx], ds.tagsis[idx],
                           ds.wavenumbers, ds.target_names, ds.name)


def cv_score(train_ds, prep, nc, kan_params, folds, seed=SEED):
    """Grouped-CV R2 of a KAN configuration; preprocessing + PLS refit inside each training fold."""
    r2s = []
    for tr, va in folds:
        pp = Preprocessor(prep).fit(train_ds.X[tr])
        Sp_tr, Sp_va = pp.transform(train_ds.X[tr]), pp.transform(train_ds.X[va])
        f = PLSFeatures(nc).fit(Sp_tr, train_ds.y[tr])
        Xi_tr, Xi_va = f.transform(Sp_tr), f.transform(Sp_va)
        m = KANModel(seed=seed, **kan_params).fit(Xi_tr, train_ds.y[tr])
        r2s.append(r2_score(train_ds.y[va], m.predict(Xi_va)))
    return float(np.mean(r2s)), float(np.std(r2s)), r2s


def main():
    abl_rows, mlp_rows, par_rows = [], [], []
    for food, (loader, prep, nc) in FOODS.items():
        t0 = time.time()
        ds = loader()
        tr, te = group_holdout_split(ds.groups, 0.30, SEED)
        train_ds = subset(ds, tr)
        folds = stratified_group_kfold(train_ds.groups, train_ds.tagsis, n_splits=5, seed=SEED)
        print(f"\n{'='*70}\n{LABEL[food]}: n_train={len(tr)} groups={len(set(train_ds.groups))} "
              f"prep={prep} n_components={nc}", flush=True)

        # ---------- architecture / regularisation ablations ----------
        base_mean = None
        for name, over in ABLATIONS:
            p = {"width_hidden": (3,), "grid": 5, "k": 3, "lamb": 0.001}
            p.update(over)
            mean, sd, _ = cv_score(train_ds, prep, nc, p, folds)
            if base_mean is None:
                base_mean = mean
            abl_rows.append({"Food": LABEL[food], "Block": "Architecture / regularisation",
                             "Ablation": name, "CV_R2_mean": round(mean, 4),
                             "CV_R2_sd": round(sd, 4), "Delta_vs_baseline": round(mean - base_mean, 4)})
            print(f"  {name:42s} R2={mean:.4f} +/- {sd:.4f}  (d={mean-base_mean:+.4f})", flush=True)

        # ---------- preprocessing ablation ----------
        for pm in PREPROCS:
            p = {"width_hidden": (3,), "grid": 5, "k": 3, "lamb": 0.001}
            mean, sd, _ = cv_score(train_ds, pm, nc, p, folds)
            tag = f"Preprocessing {pm}" + (" (selected)" if pm == prep else "")
            abl_rows.append({"Food": LABEL[food], "Block": "Preprocessing",
                             "Ablation": tag, "CV_R2_mean": round(mean, 4),
                             "CV_R2_sd": round(sd, 4), "Delta_vs_baseline": round(mean - base_mean, 4)})
            print(f"  {tag:42s} R2={mean:.4f} +/- {sd:.4f}", flush=True)

        # ---------- parameter-matched MLP ----------
        # Count the published KAN's real trainable parameters, then pick the single-hidden-layer
        # MLP width whose parameter count is closest to it.
        pp = Preprocessor(prep).fit(ds.X[tr])
        f = PLSFeatures(nc).fit(pp.transform(ds.X[tr]), ds.y[tr])
        Z = f.transform(pp.transform(ds.X[tr]))
        kan_n = KANModel(width_hidden=(3,), grid=5, k=3, seed=SEED).fit(Z, ds.y[tr]).n_params()
        best_h, best_gap = None, None
        for h in range(2, 200):
            n = MLPModel(hidden=(h,), seed=SEED).fit(Z[:32], ds.y[tr][:32]).n_params()
            gap = abs(n - kan_n)
            if best_gap is None or gap < best_gap:
                best_h, best_gap, best_n = h, gap, n
        print(f"  KAN n_params={kan_n} -> matched MLP hidden=({best_h},) n_params={best_n}", flush=True)
        par_rows.append({"Food": LABEL[food], "KAN_n_params": kan_n,
                         "Matched_MLP_hidden": best_h, "Matched_MLP_n_params": best_n})

        for mname, mk in [("KAN (published)", None),
                          (f"Parameter-matched MLP ({best_n} params)", best_h)]:
            r2s = []
            for tr_i, va_i in folds:
                ppf = Preprocessor(prep).fit(train_ds.X[tr_i])
                A, B = ppf.transform(train_ds.X[tr_i]), ppf.transform(train_ds.X[va_i])
                ff = PLSFeatures(nc).fit(A, train_ds.y[tr_i])
                Xa, Xb = ff.transform(A), ff.transform(B)
                if mk is None:
                    m = KANModel(width_hidden=(3,), grid=5, k=3, seed=SEED).fit(Xa, train_ds.y[tr_i])
                else:
                    m = MLPModel(hidden=(mk,), seed=SEED).fit(Xa, train_ds.y[tr_i])
                r2s.append(r2_score(train_ds.y[va_i], m.predict(Xb)))
            mlp_rows.append({"Food": LABEL[food], "Model": mname,
                             "CV_R2_mean": round(float(np.mean(r2s)), 4),
                             "CV_R2_sd": round(float(np.std(r2s)), 4)})
            print(f"  {mname:42s} R2={np.mean(r2s):.4f} +/- {np.std(r2s):.4f}", flush=True)
        print(f"  [{food} done in {time.time()-t0:.0f}s]", flush=True)

    pd.DataFrame(abl_rows).to_csv(f"{OUT}/ablation_fixed.csv", index=False)
    pd.DataFrame(mlp_rows).to_csv(f"{OUT}/matched_mlp_fixed.csv", index=False)
    pd.DataFrame(par_rows).to_csv(f"{OUT}/kan_params.csv", index=False)
    print("\nWrote ablation_fixed.csv, matched_mlp_fixed.csv, kan_params.csv")


if __name__ == "__main__":
    main()
