"""Corrected leave-one-BRAND-out, using the paper's own loaders / preprocessing / tuned params."""
import sys, os, re, json, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\kan")
os.chdir(r"C:\kan")
os.environ.setdefault("KAN2_DIR", r"C:\Users\abdulhamid batayhi\Desktop\kan2")

from sklearn.metrics import r2_score, mean_squared_error
from paper2.loaders import load_oil, load_coffee, load_juice
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.models import build_model, front_end_components

BRAND = {
    "oil":    lambda g: g[0],
    "coffee": lambda g: re.match(r"(\d+)\.kahve", g).group(1),
    "juice":  lambda g: re.match(r"p(\d)", g).group(1),
}
FOODS = {
    "oil":    (load_oil, "snv", {"PLS": {"n_components": 8},
                                 "MLP": {"hidden": (64, 32), "n_components": 8},
                                 "KAN": {"width_hidden": (3,), "grid": 5, "n_components": 8}}),
    "coffee": (load_coffee, "snv", {"PLS": {"n_components": 8},
                                    "MLP": {"hidden": (128, 64), "n_components": 12},
                                    "KAN": {"width_hidden": (3,), "grid": 5, "n_components": 16}}),
    "juice":  (load_juice, "sg1", {"PLS": {"n_components": 8},
                                   "MLP": {"hidden": (64, 32), "n_components": 8},
                                   "KAN": {"width_hidden": (3,), "grid": 5, "n_components": 12}}),
}
SEEDS = [42, 7, 2024]
rows = []
for food, (loader, prep, tuned) in FOODS.items():
    ds = loader()
    brands = np.array([BRAND[food](g) for g in ds.groups])
    print(f"\n=== {food}: brands {sorted(set(brands))}  n={len(ds.y)}", flush=True)
    for b in sorted(set(brands)):
        te = brands == b
        tr = ~te
        pp = Preprocessor(prep).fit(ds.X[tr])
        Sp_tr, Sp_te = pp.transform(ds.X[tr]), pp.transform(ds.X[te])
        cache = {}
        for name in ["PLS", "MLP", "KAN"]:
            mp = dict(tuned[name])
            nc = front_end_components(name, mp, 12)
            if nc is None:
                Xi_tr, Xi_te = Sp_tr, Sp_te
            else:
                if nc not in cache:
                    f = PLSFeatures(nc).fit(Sp_tr, ds.y[tr])
                    cache[nc] = (f.transform(Sp_tr), f.transform(Sp_te))
                Xi_tr, Xi_te = cache[nc]
                mp = {k: v for k, v in mp.items() if k != "n_components"}
            seeds = [42] if name == "PLS" else SEEDS
            for s in seeds:
                m = build_model(name, Xi_tr.shape[1], ds.y.shape[1], seed=s, **mp)
                m.fit(Xi_tr, ds.y[tr])
                p = m.predict(Xi_te)[:, 0]
                r2 = r2_score(ds.y[te, 0], p)
                rmse = float(np.sqrt(mean_squared_error(ds.y[te, 0], p)))
                rows.append({"food": food, "brand": b, "model": name, "seed": s,
                             "R2": round(r2, 4), "RMSE": round(rmse, 3)})
                print(f"  brand {b} {name} seed{s}: R2={r2:.4f} RMSE={rmse:.2f}", flush=True)
df = pd.DataFrame(rows)
out = r"C:\kan\results_paper2\lobo_fixed_raw.csv"
df.to_csv(out, index=False)
print("\n===== PER-FOLD MEAN OVER SEEDS =====")
fold = df.groupby(["food", "brand", "model"])[["R2", "RMSE"]].mean().reset_index()
print(fold.pivot_table(index=["food", "brand"], columns="model", values="R2").round(3))
print("\n===== SUMMARY (mean +/- sd over 5 held-out brands) =====")
s = fold.groupby(["food", "model"])["R2"].agg(["mean", "std", "min", "median"]).round(3)
print(s)
s.to_csv(r"C:\kan\results_paper2\lobo_fixed_summary.csv")
