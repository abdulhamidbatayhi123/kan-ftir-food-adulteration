"""Generic publication figures for Paper #2 (single-target, food-agnostic)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paper2 import figstyle

figstyle.apply()


def plot_mean_spectra2(ds, out_path):
    """Mean spectrum of pure (authentic==100) vs most-adulterated (authentic==min) samples."""
    fig, ax = plt.subplots(figsize=(11, 6))
    pure = ds.y[:, 0] >= 99.999
    adult = ds.y[:, 0] <= ds.y[:, 0].min() + 1e-6
    if pure.sum():
        ax.plot(ds.wavenumbers, ds.X[pure].mean(0), lw=1.3, label=f"Pure (n={int(pure.sum())})")
    if adult.sum():
        ax.plot(ds.wavenumbers, ds.X[adult].mean(0), lw=1.3,
                label=f"Most adulterated, {100 - ds.y[:,0].min():.0f}% (n={int(adult.sum())})")
    ax.invert_xaxis()
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Absorbance")
    ax.set_title(f"Mean FTIR spectra — {ds.name}")
    ax.legend()
    plt.tight_layout()
    figstyle.save(fig, out_path)
    plt.close()


def plot_cv_box2(cv, model_names, out_path, ylabel="R$^2$ (repeated GroupKFold)"):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot([cv[m]["R2_mean"] for m in model_names], tick_labels=model_names, patch_artist=True)
    ax.set_ylabel(ylabel)
    ax.set_title("Repeated group-CV R$^2$ distribution")
    plt.tight_layout()
    figstyle.save(fig, out_path)
    plt.close()


def plot_parity(y_true, preds, out_path, title=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    lo = float(min(np.min(y_true), *[p.min() for p in preds.values()]))
    hi = float(max(np.max(y_true), *[p.max() for p in preds.values()]))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6)
    for name, p in preds.items():
        ax.scatter(y_true, p, s=14, alpha=0.6, label=name)
    ax.set_xlabel("Measured authentic fraction (%)")
    ax.set_ylabel("Predicted authentic fraction (%)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    figstyle.save(fig, out_path)
    plt.close()
