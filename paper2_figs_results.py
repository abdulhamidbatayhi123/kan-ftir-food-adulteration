"""Publication figures for the revision (MDPI Foods, foods-4481855).

Fig_1_spectra_panels      (a)(b)(c) mean RAW spectra + diagnostic band annotations  [R2-C3, R2-C4, R3-C5]
Fig_3b_parity_cvpooled    olive-oil parity from POOLED out-of-fold predictions, all 11 levels [R3-C6]
Fig_4_robustness_panels   (a)(b)(c) hold-out R2 over 10 grouped splits              [R3-C5]
Fig_LOBO                  per-brand leave-one-brand-out R2                          [R1-C5]
Fig_ablation              KAN ablation deltas                                       [R1-C7]
Fig_stability             symbolic-equation stability across seeds/folds/preprocessing [R1-C6]

All panels: Times New Roman, vector PDF + 600 dpi PNG, colour-blind-safe palette.
"""
import os, sys, ast, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"C:\kan")
sys.path.insert(0, r"C:\kan")
os.environ.setdefault("KAN2_DIR", r"C:\Users\abdulhamid batayhi\Desktop\kan2")
warnings.filterwarnings("ignore")

from sklearn.metrics import r2_score
from kanfood.data import SpectralDataset
from kanfood.split import group_holdout_split, stratified_group_kfold
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.models import PLSModel, KANModel
from paper2.loaders import load_oil, load_coffee, load_juice

OUT, RES, SEED = "results_paper2", "paper2/results", 42
FOODS = [("oil", load_oil, "Olive oil", "snv", 8), ("coffee", load_coffee, "Coffee", "snv", 16),
         ("juice", load_juice, "Fruit juice", "sg1", 12)]
MODELS = ["PLS", "SVM", "RF", "MLP", "CNN", "KAN"]
C_KAN, C_PLS, C_MLP = "#c1121f", "#005f8a", "#e08a00"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 7.8, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
    "axes.linewidth": 0.9, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.dpi": 600,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}/{name}")


def panel_tag(ax, t):
    ax.text(0.012, 0.965, t, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", bbox=dict(boxstyle="square,pad=0.28", facecolor="white",
                                           edgecolor="0.6", linewidth=0.7))


# --------------------------------------------------------------------- Fig 1
ANNOT = {
    "oil":    [(3006, "=C–H\ncis"), (2922, "CH$_2$ asym"), (2853, "CH$_2$ sym"),
               (1743, "ester C=O"), (1464, "CH$_2$ scissor"), (1160, "C–O")],
    "coffee": [(3300, "O–H"), (2922, "C–H"), (1743, "C=O lipid"),
               (1540, "aromatic C=C"), (1370, "C–N"), (1050, "C–O starch")],
    "juice":  [(3300, "O–H broad"), (1720, "COOH acid"), (1640, "H$_2$O bend"),
               (1415, "COO$^-$"), (1050, "C–O sugar")],
}


def fig_spectra():
    fig, axes = plt.subplots(3, 1, figsize=(6.9, 8.4))
    for ax, (key, loader, label, _, _), tag in zip(axes, FOODS, "abc"):
        ds = loader()
        pure = ds.y[:, 0] >= 99.999
        adult = ds.y[:, 0] <= ds.y[:, 0].min() + 1e-6
        wn = ds.wavenumbers
        ax.plot(wn, ds.X[pure].mean(0), lw=1.2, color=C_PLS,
                label=f"Authentic (0 % adulterant, n = {int(pure.sum())} spectra)")
        ax.plot(wn, ds.X[adult].mean(0), lw=1.2, color=C_KAN, ls="--",
                label=f"{100 - ds.y[:,0].min():.0f} % adulterant (n = {int(adult.sum())} spectra)")
        ymax = max(ds.X[pure].mean(0).max(), ds.X[adult].mean(0).max())
        for j, (w, t) in enumerate(ANNOT[key]):
            if wn.min() <= w <= wn.max():
                yl = ymax * (1.03 if j % 2 == 0 else 1.30)
                ax.axvline(w, color="0.72", lw=0.6, ls=":", zorder=0, ymax=0.999)
                ax.annotate(t, xy=(w, yl), fontsize=6.4, ha="center", va="bottom",
                            color="0.32", rotation=90, linespacing=1.0)
        ax.set_ylim(top=ymax * 1.72)
        ax.invert_xaxis()
        ax.set_ylabel("Absorbance (a.u.)")
        ax.set_title(f"{label} — mean raw ATR–FTIR spectra", loc="left", fontweight="bold")
        ax.legend(frameon=False, loc="upper right", handlelength=1.6)
        panel_tag(ax, f"({tag})")
    axes[-1].set_xlabel("Wavenumber (cm$^{-1}$)")
    fig.tight_layout()
    save(fig, "Fig_1_spectra_panels")


# --------------------------------------------------------------------- Fig 3b
def fig_parity_pooled(repeats=5):
    """Pooled out-of-fold predictions over repeated grouped CV -> every level is represented."""
    ds = load_oil()
    tr, _ = group_holdout_split(ds.groups, 0.30, SEED)   # keep the paper's convention: CV on TRAIN
    sub = SpectralDataset(ds.X, ds.y, ds.groups, ds.tagsis, ds.wavenumbers, ds.target_names, ds.name)
    yt, pp_pls, pp_kan = [], [], []
    for r in range(repeats):
        for a, b in stratified_group_kfold(sub.groups, sub.tagsis, 5, SEED + r):
            pre = Preprocessor("snv").fit(sub.X[a])
            A, B = pre.transform(sub.X[a]), pre.transform(sub.X[b])
            pls = PLSModel(n_components=8).fit(A, sub.y[a])
            f = PLSFeatures(8).fit(A, sub.y[a])
            kan = KANModel(width_hidden=(3,), grid=5, k=3, seed=SEED).fit(f.transform(A), sub.y[a])
            yt.append(sub.y[b, 0])
            pp_pls.append(pls.predict(B)[:, 0])
            pp_kan.append(kan.predict(f.transform(B))[:, 0])
        print(f"  parity repeat {r+1}/{repeats} done", flush=True)
    yt = np.concatenate(yt); pp_pls = np.concatenate(pp_pls); pp_kan = np.concatenate(pp_kan)
    np.savez(f"{OUT}/parity_pooled_oil.npz", y=yt, pls=pp_pls, kan=pp_kan)

    fig, ax = plt.subplots(figsize=(5.3, 5.3))
    lo, hi = 66, 104
    ax.plot([lo, hi], [lo, hi], color="0.35", lw=0.9, ls="--", zorder=1, label="1:1 line")
    ax.scatter(yt, pp_pls, s=7, alpha=0.32, color=C_PLS, lw=0,
               label=f"PLS  (R² = {r2_score(yt, pp_pls):.3f})")
    ax.scatter(yt, pp_kan, s=7, alpha=0.32, color=C_KAN, lw=0,
               label=f"KAN  (R² = {r2_score(yt, pp_kan):.3f})")
    for lv in sorted(set(np.round(yt, 3))):
        m = np.isclose(yt, lv)
        ax.errorbar(lv, pp_kan[m].mean(), yerr=pp_kan[m].std(), fmt="o", ms=4.2,
                    color=C_KAN, mfc="white", mew=1.1, elinewidth=1.0, capsize=2.4, zorder=4)
        ax.errorbar(lv, pp_pls[m].mean(), yerr=pp_pls[m].std(), fmt="s", ms=4.0,
                    color=C_PLS, mfc="white", mew=1.1, elinewidth=1.0, capsize=2.4, zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xticks(range(70, 101, 3))
    ax.set_xlabel("Reference authentic olive-oil fraction (%)")
    ax.set_ylabel("Predicted authentic olive-oil fraction (%)")
    ax.set_title("Olive oil — pooled out-of-fold predictions\n"
                 "(repeated 5 × 5 grouped CV; all 11 concentration levels, 55 blends)",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "Fig_3b_parity_cvpooled")


# --------------------------------------------------------------------- Fig 4
def fig_robustness():
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.5), sharey=True)
    for ax, (key, _, label, _, _), tag in zip(axes, FOODS, "abc"):
        df = pd.read_csv(f"{RES}/{key}/Table_robustness_perseed.csv")
        data = [df[m].values for m in MODELS]
        bp = ax.boxplot(data, tick_labels=MODELS, patch_artist=True, widths=0.62,
                        medianprops=dict(color="black", lw=1.1),
                        flierprops=dict(marker="o", ms=2.6, mfc="0.4", mec="none"))
        for i, b in enumerate(bp["boxes"]):
            b.set(facecolor=C_KAN if MODELS[i] == "KAN" else "#d8d8d8",
                  alpha=0.85 if MODELS[i] == "KAN" else 1.0, edgecolor="0.3", lw=0.8)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        panel_tag(ax, f"({tag})")
    axes[0].set_ylabel("Hold-out R² (10 independent grouped splits)")
    fig.tight_layout()
    save(fig, "Fig_4_robustness_panels")


# --------------------------------------------------------------------- LOBO
def fig_lobo():
    raw = pd.read_csv(f"{OUT}/lobo_fixed_raw.csv")
    fold = raw.groupby(["food", "brand", "model"])["R2"].mean().reset_index()
    names = {"oil": "Olive oil", "coffee": "Coffee", "juice": "Fruit juice"}
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.6), sharey=True)
    col = {"PLS": C_PLS, "MLP": C_MLP, "KAN": C_KAN}
    for ax, key, tag in zip(axes, ["oil", "coffee", "juice"], "abc"):
        d = fold[fold.food == key]
        brands = sorted(d.brand.unique())
        w, x = 0.26, np.arange(len(brands))
        for i, m in enumerate(["PLS", "MLP", "KAN"]):
            v = [d[(d.brand == b) & (d.model == m)].R2.values[0] for b in brands]
            ax.bar(x + (i - 1) * w, np.clip(v, -1.35, None), w, color=col[m], label=m,
                   edgecolor="0.25", linewidth=0.5)
            med = np.median(v)
            ax.axhline(med, color=col[m], lw=0.9, ls=":", alpha=0.85)
        ax.axhline(0, color="0.25", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([f"B{b}" for b in brands])
        ax.set_xlabel("held-out brand")
        ax.set_title(names[key], loc="left", fontweight="bold")
        ax.set_ylim(-1.45, 1.12)
        panel_tag(ax, f"({tag})")
    axes[0].set_ylabel("R² on the held-out brand")
    axes[0].legend(frameon=False, loc="lower left", ncol=3)
    fig.suptitle("Leave-one-brand-out generalisation (bars = mean of 3 seeds; dotted = per-model median)",
                 x=0.012, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "Fig_LOBO")


# --------------------------------------------------------------------- ablation
def fig_ablation():
    df = pd.read_csv(f"{OUT}/ablation_fixed.csv")
    foods = ["Olive oil", "Coffee", "Fruit juice"]
    LO = -0.45
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 5.0), sharex=True)
    for ax, food, tag in zip(axes, foods, "abc"):
        d = df[df.Food == food].iloc[::-1]
        y = np.arange(len(d))
        base = d[d.Ablation.str.startswith("Baseline")].CV_R2_mean.values[0]
        cols = [C_KAN if a.startswith("Baseline") else ("#7a9ec4" if b.startswith("Arch") else "#9fbf8f")
                for a, b in zip(d.Ablation, d.Block)]
        vals = d.CV_R2_mean.values
        shown = np.clip(vals, LO + 0.03, None)
        errs = np.where(vals < LO + 0.03, 0.0, d.CV_R2_sd.values)
        ax.barh(y, shown, xerr=errs, color=cols, edgecolor="0.25", linewidth=0.5,
                error_kw=dict(elinewidth=0.8, capsize=2))
        for yi, v in zip(y, vals):
            if v < LO + 0.03:
                ax.text(LO + 0.05, yi, f"{v:.2f} →", ha="left", va="center",
                        fontsize=6.6, color="white", fontweight="bold")
        ax.axvline(base, color=C_KAN, ls="--", lw=1.0)
        ax.axvline(0, color="0.35", lw=0.7)
        ax.set_yticks(y); ax.set_yticklabels(d.Ablation, fontsize=6.9)
        ax.set_xlim(LO, 1.05); ax.set_ylim(-0.9, len(d) - 0.4)
        ax.set_title(f"({tag})  {food}   —   published config R² = {base:.3f}",
                     loc="left", fontweight="bold", fontsize=9.0)
        ax.set_xlabel("Grouped-CV R² on the training partition")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=C_KAN, edgecolor="0.25", label="published configuration"),
                        Patch(facecolor="#7a9ec4", edgecolor="0.25", label="architecture / regularisation"),
                        Patch(facecolor="#9fbf8f", edgecolor="0.25", label="preprocessing")],
               frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.035))
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    save(fig, "Fig_ablation")


# --------------------------------------------------------------------- stability
def fig_stability():
    seeds = pd.read_csv(f"{OUT}/stability_seeds.csv")
    summ = pd.read_csv(f"{OUT}/stability_summary.csv")
    foods = ["Olive oil", "Coffee", "Fruit juice"]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.8))

    ax = axes[0]
    for i, f in enumerate(foods):
        d = seeds[seeds.Food == f]
        ax.scatter([i] * len(d) + np.random.RandomState(0).uniform(-.09, .09, len(d)),
                   d.Symbolic_holdout_R2, s=18, color=C_KAN, alpha=0.75, lw=0)
        ax.hlines(d.Symbolic_holdout_R2.mean(), i - .22, i + .22, color="black", lw=1.3)
    ax.set_xticks(range(3)); ax.set_xticklabels(foods, rotation=12)
    ax.set_ylabel("Symbolic-equation hold-out R²")
    ax.set_title("Across 10 random seeds", loc="left", fontweight="bold")
    panel_tag(ax, "(a)")

    ax = axes[1]
    w, x = 0.26, np.arange(3)
    for i, (c, lab) in enumerate([("Top3_overlap_seeds", "seeds"), ("Top3_overlap_folds", "folds"),
                                  ("Top3_overlap_preproc", "preprocessing")]):
        ax.bar(x + (i - 1) * w, [summ[summ.Food == f][c].values[0] for f in foods], w,
               label=lab, edgecolor="0.25", linewidth=0.5,
               color=[C_PLS, C_MLP, "#6a9a5b"][i])
    ax.set_xticks(x); ax.set_xticklabels(foods, rotation=12)
    ax.set_ylim(0, 1.16); ax.set_ylabel("Mean pairwise top-3 overlap")
    ax.set_title("Importance-ranking stability", loc="left", fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    panel_tag(ax, "(b)")

    ax = axes[2]
    for i, (c, lab) in enumerate([("Spearman_seeds", "seeds"), ("Spearman_folds", "folds"),
                                  ("Spearman_preproc", "preprocessing")]):
        ax.bar(x + (i - 1) * w, [summ[summ.Food == f][c].values[0] for f in foods], w,
               label=lab, edgecolor="0.25", linewidth=0.5,
               color=[C_PLS, C_MLP, "#6a9a5b"][i])
    ax.set_xticks(x); ax.set_xticklabels(foods, rotation=12)
    ax.set_ylim(-0.1, 1.16); ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("Mean pairwise Spearman ρ")
    ax.set_title("Rank correlation of importances", loc="left", fontweight="bold")
    panel_tag(ax, "(c)")
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.045), title="repeated across")
    fig.tight_layout()
    save(fig, "Fig_stability")


if __name__ == "__main__":
    which = sys.argv[1:] or ["spectra", "parity", "robustness", "lobo", "ablation", "stability"]
    fns = {"spectra": fig_spectra, "parity": fig_parity_pooled, "robustness": fig_robustness,
           "lobo": fig_lobo, "ablation": fig_ablation, "stability": fig_stability}
    for w in which:
        print(f"--- {w}")
        fns[w]()
