"""Intrinsic (KAN) vs post-hoc (SHAP + permutation) interpretability — Paper #2.

On the PLS-score inputs of the compact (3,) KAN, compare three importance rankings on the hold-out:
(1) KAN intrinsic = response magnitude per latent (std of the learned univariate function),
(2) model-agnostic permutation importance, (3) real post-hoc SHAP (KernelExplainer on the KAN).
Reports Spearman agreement and a grouped-bar figure. Point: KAN's *intrinsic* importance agrees with
post-hoc SHAP (so the interpretation is trustworthy) while ONLY KAN also yields the closed-form
equation + functional shapes. Per food -> paper2/results/<food>/.
Run: python -m paper2.shap_compare <oil|coffee|juice>"""
import sys
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import r2_score
import shap

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from kanfood._paths import data_path
from kanfood.split import group_holdout_split
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.interpret import fit_kan
from paper2.loaders import load_oil, load_coffee, load_juice
from paper2 import figstyle

figstyle.apply()
LOADERS = {"oil": load_oil, "coffee": load_coffee, "juice": load_juice}
SEED = 42
NC = 8          # compact equation front-end (matches interpret_food)


def _meta(out, key, default):
    p = out / f"{out.name}_meta.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8")).get(key, default)
        except Exception:
            pass
    return default


def main(food):
    out = data_path("KANFOOD_PAPER2_OUT", "paper2", "results") / food
    prep = _meta(out, "preprocess", "snv")
    ds = LOADERS[food]()
    tr, te = group_holdout_split(ds.groups, 0.30, SEED)
    pp = Preprocessor(prep).fit(ds.X[tr])
    Sp_tr, Sp_te = pp.transform(ds.X[tr]), pp.transform(ds.X[te])
    plsf = PLSFeatures(NC).fit(Sp_tr, ds.y[tr])
    Ztr, Zte = plsf.transform(Sp_tr), plsf.transform(Sp_te)
    sx, sy = MinMaxScaler((-1, 1)), StandardScaler()
    Zs, ys = sx.fit_transform(Ztr), sy.fit_transform(ds.y[tr])
    m, _ = fit_kan(Zs, ys, width_hidden=(3,), steps=250)

    def predict(Z):
        with torch.no_grad():
            return sy.inverse_transform(
                m(torch.tensor(sx.transform(Z), dtype=torch.float32)).numpy())[:, 0]

    base = r2_score(ds.y[te][:, 0], predict(Zte))

    # (1) KAN intrinsic: std of the learned univariate response, sweeping each latent over [-1,1]
    g = np.linspace(-1, 1, 80)
    intr = np.zeros(NC)
    for k in range(NC):
        b = np.zeros((len(g), NC)); b[:, k] = g
        with torch.no_grad():
            intr[k] = m(torch.tensor(b, dtype=torch.float32)).numpy()[:, 0].std()
    intr = intr / intr.sum()

    # (2) permutation importance (model-agnostic) on the hold-out
    rng = np.random.RandomState(SEED)
    perm = np.zeros(NC)
    for k in range(NC):
        drops = []
        for _ in range(10):
            Zp = Zte.copy(); Zp[:, k] = rng.permutation(Zp[:, k])
            drops.append(base - r2_score(ds.y[te][:, 0], predict(Zp)))
        perm[k] = max(np.mean(drops), 0)
    perm = perm / (perm.sum() + 1e-12)

    # (3) real post-hoc SHAP (KernelExplainer on the KAN), background = kmeans of train scores
    bg = shap.kmeans(Ztr, 15)
    sub = Zte[:min(60, len(Zte))]
    sv = shap.KernelExplainer(predict, bg).shap_values(sub, nsamples=200, silent=True)
    shp = np.abs(np.asarray(sv)).mean(0)
    shp = shp / (shp.sum() + 1e-12)

    rho_shap = float(spearmanr(intr, shp).correlation)
    rho_perm = float(spearmanr(intr, perm).correlation)

    df = pd.DataFrame({"component": [f"x_{i+1}" for i in range(NC)],
                       "KAN_intrinsic": np.round(intr, 3),
                       "permutation": np.round(perm, 3),
                       "SHAP": np.round(shp, 3)})
    df.to_csv(out / "Table_importance.csv", index=False)

    x = np.arange(NC); w = 0.27
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w, intr, w, label="KAN intrinsic", color="#8B5CF6")
    ax.bar(x, perm, w, label="Permutation (post-hoc)", color="#94A3B8")
    ax.bar(x + w, shp, w, label="SHAP (post-hoc)", color="#F59E0B")
    ax.set_xticks(x); ax.set_xticklabels([f"$x_{{{i+1}}}$" for i in range(NC)])
    ax.set_ylabel("Relative importance")
    ax.set_title(f"{food}: KAN intrinsic vs post-hoc SHAP / permutation importance\n"
                 f"(Spearman ρ intrinsic–SHAP = {rho_shap:.2f}, intrinsic–perm = {rho_perm:.2f}; "
                 f"only KAN also yields the equation)", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    figstyle.save(fig, out / "Fig_shap_compare.png")
    plt.close(fig)

    print(f"[{food}] intrinsic–SHAP rho={rho_shap:.3f}, intrinsic–perm rho={rho_perm:.3f}")
    print(df.to_string(index=False))
    return rho_shap, rho_perm


if __name__ == "__main__":
    food = sys.argv[1] if len(sys.argv) > 1 else "oil"
    assert food in LOADERS, f"food must be one of {list(LOADERS)}"
    main(food)
