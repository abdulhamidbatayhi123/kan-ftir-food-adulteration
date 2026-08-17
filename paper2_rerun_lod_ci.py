"""LOD/LOQ 95% CIs consistent with the paper's Table 3.
Same estimator as paper2/interpret_food.lod_table (LOD = 3.3*sigma/|S|), cluster-bootstrapped
over whole physical samples on the SAME hold-out predictions used for the published point values."""
import numpy as np, pandas as pd, os, sys
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"C:\kan")
MODELS = ["PLS", "SVM", "RF", "MLP", "CNN", "KAN"]
LABEL = {"oil": "Olive oil", "coffee": "Coffee", "juice": "Fruit juice"}

def lod_loq(yt, yp):
    s, b = np.polyfit(yt, yp, 1)
    if s == 0: return np.nan, np.nan
    sigma = float(np.std(yp - (s * yt + b), ddof=2))
    return 3.3 * sigma / abs(s), 10.0 * sigma / abs(s)

rows = []
for food in ["oil", "coffee", "juice"]:
    a = np.load(f"paper2/results/{food}/{food}_artifacts.npz", allow_pickle=True)
    yt, gr = a["y_test"][:, 0], np.asarray(a["groups_test"])
    uniq = np.unique(gr); idx_by = {g: np.where(gr == g)[0] for g in uniq}
    for m in MODELS:
        yp = a[f"pred_{m}"]
        lod, loq = lod_loq(yt, yp)
        rng = np.random.RandomState(42)
        bl, bq = [], []
        for _ in range(2000):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in chosen])
            if len(np.unique(yt[idx])) < 3: continue
            l, q = lod_loq(yt[idx], yp[idx])
            if np.isfinite(l) and l < 500: bl.append(l); bq.append(q)
        rows.append({"Food": LABEL[food], "Model": m,
                     "LOD": round(lod, 1),
                     "LOD_CI": f"[{np.percentile(bl,2.5):.1f}, {np.percentile(bl,97.5):.1f}]",
                     "LOQ": round(loq, 1),
                     "LOQ_CI": f"[{np.percentile(bq,2.5):.1f}, {np.percentile(bq,97.5):.1f}]"})
df = pd.DataFrame(rows)
df.to_csv("results_paper2/lod_ci_fixed.csv", index=False)
print(df.to_string(index=False))
