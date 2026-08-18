"""Sensitivity of the fruit-juice results to the disputed composition entry for sample p59.

The spreadsheet records p59 as 65 % orange juice; the sample-coding scheme (100 - 5n, followed by
all 54 other samples) implies 55 %. The analysis uses 55 %. This script re-runs the fruit-juice
benchmark both ways so the dependence can be reported rather than assumed.
"""
import sys, os
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"C:\kan"); sys.path.insert(0, r"C:\kan")
os.environ.setdefault("KAN2_DIR", r"C:\Users\abdulhamid batayhi\Desktop\kan2")

from sklearn.metrics import r2_score
from kanfood.split import stratified_group_kfold
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.models import PLSModel, MLPModel, KANModel
import paper2.loaders as L

rows = []
for label, corr in [("p59 = 55 % (used in the paper)", {"p59": 55.0}),
                    ("p59 = 65 % (as recorded)", None)]:
    L.JUICE_CORRECTIONS = corr or {}
    ds = L._load_kan2("meyve suyu tağşiş.xlsx", "Sayfa2", 0, "Portakal suyu oranı",
                      "Elma suyu oranı", "Tağşiş var mı", L.juice_group_key, "juice",
                      "Orange juice %", corrections=corr)
    print(f"\n--- {label}:  n={len(ds.y)}  levels={sorted(set(ds.y[:,0].round()))}", flush=True)
    for rep in range(3):
        folds = stratified_group_kfold(ds.groups, ds.tagsis, 5, 42 + rep)
        for tr, va in folds:
            pp = Preprocessor("sg1").fit(ds.X[tr])
            A, B = pp.transform(ds.X[tr]), pp.transform(ds.X[va])
            f = PLSFeatures(12).fit(A, ds.y[tr])
            Xa, Xb = f.transform(A), f.transform(B)
            for name, m in [("PLS", PLSModel(n_components=8)),
                            ("MLP", MLPModel(hidden=(64, 32), seed=42)),
                            ("KAN", KANModel(width_hidden=(3,), grid=5, k=3, seed=42))]:
                Xtr, Xte = (A, B) if name == "PLS" else (Xa, Xb)
                m.fit(Xtr, ds.y[tr])
                rows.append({"setting": label, "model": name,
                             "R2": r2_score(ds.y[va], m.predict(Xte))})
df = pd.DataFrame(rows)
out = df.groupby(["model", "setting"])["R2"].agg(["mean", "std"]).round(4).reset_index()
print("\n================ SENSITIVITY TO THE p59 ENTRY ================")
print(out.to_string(index=False))
piv = df.groupby(["model", "setting"])["R2"].mean().unstack()
piv["difference"] = (piv.iloc[:, 1] - piv.iloc[:, 0]).round(4)
print("\n", piv.round(4).to_string())
df.to_csv("results_paper2/p59_sensitivity_raw.csv", index=False)
out.to_csv("results_paper2/p59_sensitivity.csv", index=False)
print("\nsaved results_paper2/p59_sensitivity.csv")
