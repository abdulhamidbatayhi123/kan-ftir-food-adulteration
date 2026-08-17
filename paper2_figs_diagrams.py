"""Publication-quality methodology and validation diagrams (R2-C2, R1-C4).

Drawn natively in matplotlib -> vector PDF + 600 dpi PNG, Times New Roman, no external service.

Two factual corrections against the earlier mermaid drafts:
  * PLS and the 1-D CNN consume the FULL preprocessed spectrum; only SVR/RF/MLP/KAN are fed
    PLS latent scores (manuscript Section 2.4).
  * The hold-out is split by PHYSICAL SAMPLE (one prepared blend), NOT by brand -- every brand
    appears in both partitions. Brand-level splitting is the separate LOBO experiment.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

os.chdir(r"C:\kan")
OUT = "results_paper2"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "savefig.bbox": "tight", "savefig.dpi": 600,
})

INK = "#1a1a1a"
BLUE_F, BLUE_E = "#dce9f7", "#2f6fb0"
GREY_F, GREY_E = "#f2f2f2", "#8a8a8a"
GOLD_F, GOLD_E = "#fdf0d0", "#c8912a"
GREEN_F, GREEN_E = "#dff0e2", "#3d8f52"
RED_F, RED_E = "#fbe0e0", "#c04a4a"


def box(ax, x, y, w, h, text, fc=GREY_F, ec=GREY_E, fs=8.5, weight="normal", r=0.02):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0.004,rounding_size={r}",
                                linewidth=1.1, facecolor=fc, edgecolor=ec, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK,
            zorder=3, linespacing=1.35, fontweight=weight)


def arrow(ax, p, q, style="-|>", ls="-", color=INK, rad=0.0, lw=1.1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, linewidth=lw,
                                 color=color, linestyle=ls, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1.5, shrinkB=1.5))


def label(ax, x, y, t, fs=7.6, style="italic", color="#555555"):
    ax.text(x, y, t, ha="center", va="center", fontsize=fs, style=style, color=color, zorder=4)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.png / .pdf")


# ----------------------------------------------------------------------------- methodology
def methodology():
    fig, ax = plt.subplots(figsize=(7.2, 8.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 12.2); ax.axis("off")

    box(ax, 5, 11.6, 6.0, 0.72,
        "Raw ATR–FTIR spectra\n4000–600 cm$^{-1}$, 4 cm$^{-1}$, 16 scans", fc="white", ec=INK, weight="bold")
    ax.text(5, 10.99, "3 matrices × 5 brands × 11 levels = 55 physical blends per matrix",
            ha="center", va="center", fontsize=7.4, style="italic", color="#555555", zorder=5,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none"))

    box(ax, 5, 10.35, 6.6, 0.58,
        "Preprocessing selected on TRAINING folds only (PLS proxy)", fc=GOLD_F, ec=GOLD_E)
    arrow(ax, (5, 11.24), (5, 10.64))

    box(ax, 2.35, 9.35, 3.9, 0.62, "SNV\nolive oil, coffee", fc=GREY_F, ec=GREY_E)
    box(ax, 7.65, 9.35, 3.9, 0.62, "1st-derivative Savitzky–Golay\nfruit juice", fc=GREY_F, ec=GREY_E)
    arrow(ax, (5, 10.06), (2.9, 9.66), rad=0.18)
    arrow(ax, (5, 10.06), (7.1, 9.66), rad=-0.18)

    box(ax, 5, 8.35, 5.4, 0.55, "Preprocessed individual spectra", fc="white", ec=INK, weight="bold")
    arrow(ax, (2.7, 9.04), (4.4, 8.63), rad=-0.18)
    arrow(ax, (7.3, 9.04), (5.6, 8.63), rad=0.18)

    # the split: two front-ends
    label(ax, 5, 7.86, "two model front-ends", fs=7.6)
    box(ax, 2.35, 7.15, 4.0, 0.72,
        "Full spectrum\n(1762 channels)", fc=GREEN_F, ec=GREEN_E)
    box(ax, 7.65, 7.15, 4.2, 0.72,
        "PLS compression\n8 / 16 / 12 latent scores", fc=BLUE_F, ec=BLUE_E)
    arrow(ax, (5, 8.07), (2.9, 7.52), rad=0.18)
    arrow(ax, (5, 8.07), (7.1, 7.52), rad=-0.18)

    box(ax, 2.35, 6.05, 4.0, 0.62, "PLS regression\n1-D CNN", fc="white", ec=GREEN_E)
    box(ax, 6.55, 6.05, 2.9, 0.62, "SVR · RF · MLP", fc="white", ec=BLUE_E)
    box(ax, 8.95, 6.05, 1.7, 0.62, "KAN", fc=BLUE_F, ec=BLUE_E, weight="bold")
    arrow(ax, (2.35, 6.79), (2.35, 6.36))
    arrow(ax, (7.4, 6.79), (6.55, 6.36), rad=0.12)
    arrow(ax, (7.9, 6.79), (8.95, 6.36), rad=-0.12)

    box(ax, 5, 4.95, 8.4, 0.62,
        "Nested, leakage-free validation — split by physical sample (Fig. 2)\n"
        "inner 3-fold grouped CV for hyperparameters · repeated 5 × 5 grouped CV · independent hold-out",
        fc=GOLD_F, ec=GOLD_E, fs=8.0)
    arrow(ax, (2.35, 5.74), (3.4, 5.26), rad=-0.1)
    arrow(ax, (6.55, 5.74), (5.6, 5.26), rad=0.1)
    arrow(ax, (8.95, 5.74), (7.4, 5.26), rad=0.12)

    box(ax, 2.6, 3.85, 4.4, 0.68,
        "Quantification: R², RMSEP,\nMAE, RPD · detection: F1\n· LOD / LOQ (3σ) + 95 % CI", fc="white", ec=GREY_E, fs=8.0)
    box(ax, 7.4, 3.85, 4.4, 0.68,
        "Nadeau–Bengio corrected t-test\n+ Holm–Bonferroni across\nthe five comparisons", fc="white", ec=GREY_E, fs=8.0)
    arrow(ax, (4.0, 4.64), (2.6, 4.19), rad=-0.1)
    arrow(ax, (6.0, 4.64), (7.4, 4.19), rad=0.1)

    # interpretability chain
    ax.add_patch(Rectangle((0.55, 0.45), 8.9, 2.55, fill=False, linewidth=0.9,
                           edgecolor=BLUE_E, linestyle=(0, (4, 3)), zorder=0))
    label(ax, 5, 2.83, "KAN interpretability chain", fs=8.2, style="italic", color=BLUE_E)

    box(ax, 2.0, 2.15, 3.0, 0.6, "Pruning of\nlow-magnitude edges", fc=BLUE_F, ec=BLUE_E, fs=8.0)
    box(ax, 5.5, 2.15, 3.2, 0.6, "Symbolic conversion\n→ closed-form equation", fc=BLUE_F, ec=BLUE_E, fs=8.0)
    box(ax, 8.6, 2.15, 1.9, 0.6, "Stability\nacross runs", fc=BLUE_F, ec=BLUE_E, fs=8.0)
    arrow(ax, (3.5, 2.15), (3.9, 2.15))
    arrow(ax, (7.1, 2.15), (7.65, 2.15))
    arrow(ax, (8.95, 5.74), (8.95, 3.0), rad=0.0, ls=(0, (4, 3)), color=BLUE_E)

    box(ax, 2.6, 1.0, 4.2, 0.6, "PLS loadings → vibrational bands\n(band-level chemical reading)",
        fc="white", ec=BLUE_E, fs=8.0)
    box(ax, 7.2, 1.0, 4.0, 0.6, "Intrinsic importance vs\npost-hoc SHAP / permutation",
        fc="white", ec=BLUE_E, fs=8.0)
    arrow(ax, (4.6, 1.85), (2.9, 1.30), rad=-0.1, color=BLUE_E)
    arrow(ax, (6.4, 1.85), (7.0, 1.30), rad=0.1, color=BLUE_E)

    save(fig, "Fig_methodology_flowchart")


# ----------------------------------------------------------------------------- validation
def validation():
    fig, ax = plt.subplots(figsize=(7.4, 8.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 11.3); ax.axis("off")

    # level 1
    ax.add_patch(Rectangle((0.35, 9.25), 9.3, 1.65, facecolor="#fdfaf0",
                           edgecolor=GOLD_E, linewidth=1.0, zorder=0))
    ax.text(0.6, 10.72, "Level 1 — physical samples (the grouping unit)", fontsize=8.6,
            style="italic", color="#8a6a1a", va="center")
    for i, (x, t) in enumerate([(2.0, "Brand A\n0 % adulterant"), (4.15, "Brand A\n10 % adulterant"),
                                (6.3, "Brand B\n10 % adulterant"), (8.45, "…55 blends\nper matrix")]):
        box(ax, x, 9.82, 1.95, 0.82, t, fc="white", ec=GOLD_E, fs=8.0)

    # level 2
    ax.add_patch(Rectangle((0.35, 6.55), 9.3, 1.25, facecolor="#f7f9fc",
                           edgecolor=BLUE_E, linewidth=1.0, zorder=0))
    ax.text(0.6, 8.02, "Level 2 — replicate ATR acquisitions (repositioned on the crystal)",
            fontsize=8.6, style="italic", color=BLUE_E, va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
    reps = [(1.35, "rep 1"), (2.65, "rep 2"), (3.7, "rep 1"), (4.6, "rep 2"),
            (6.3, "rep 1 … 5"), (8.45, "…")]
    for x, t in reps:
        box(ax, x, 7.10, 0.95, 0.5, t, fc="white", ec=BLUE_E, fs=7.6)
    for src, dsts in [(2.0, (1.35, 2.65)), (4.15, (3.7, 4.6)), (6.3, (6.3,)), (8.45, (8.45,))]:
        for d in dsts:
            arrow(ax, (src, 9.41), (d, 7.35), rad=0.0, lw=0.9)

    box(ax, 5, 5.95, 7.6, 0.62,
        "Grouped partition — all replicates of one blend stay on the SAME side",
        fc=GOLD_F, ec=GOLD_E, weight="bold", fs=8.8)
    for x in (1.35, 2.65, 3.7, 4.6, 6.3, 8.45):
        arrow(ax, (x, 6.85), (5 + (x - 5) * 0.28, 6.26), rad=0.0, lw=0.9)

    box(ax, 2.6, 4.75, 4.2, 0.78,
        "TRAIN — 70 % of blends\ne.g. Brand A @ 0 %, Brand B @ 10 %", fc=BLUE_F, ec=BLUE_E, fs=8.2)
    box(ax, 7.4, 4.75, 4.2, 0.78,
        "TEST — 30 % of blends\ne.g. Brand A @ 10 %", fc=GREEN_F, ec=GREEN_E, fs=8.2)
    arrow(ax, (4.2, 5.64), (2.6, 5.14), rad=-0.1)
    arrow(ax, (5.8, 5.64), (7.4, 5.14), rad=0.1)

    ax.text(5, 3.78,
            "Brands are NOT the splitting unit — the same brand appears on both sides.\n"
            "Brand-level extrapolation is tested separately (leave-one-brand-out, Section 3.4).",
            ha="center", va="center", fontsize=8.0, style="italic", color=RED_E,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=RED_F, edgecolor=RED_E, linewidth=0.9))

    box(ax, 2.6, 2.40, 4.6, 0.86,
        "Fitted inside the TRAIN partition only:\npreprocessing choice · PLS projection ·\n"
        "hyperparameters (inner 3-fold grouped CV) · detection threshold",
        fc="white", ec=BLUE_E, fs=7.9)
    arrow(ax, (2.6, 4.36), (2.6, 4.14), lw=0.9)
    arrow(ax, (2.6, 3.42), (2.6, 2.83))

    box(ax, 7.4, 2.40, 4.2, 0.86,
        "Touched once, at the end:\nR², RMSEP, F1, LOD/LOQ\nand the symbolic-equation R²",
        fc="white", ec=GREEN_E, fs=7.9)
    arrow(ax, (7.4, 4.36), (7.4, 4.14), lw=0.9)
    arrow(ax, (7.4, 3.42), (7.4, 2.83))

    box(ax, 5, 0.95, 8.6, 0.86,
        "Repeated 5 × 5 stratified grouped cross-validation (primary estimate)  ·  "
        "single grouped hold-out (independent check)\n"
        "10 independent grouped splits (robustness)  ·  cluster bootstrap over whole blends "
        "(confidence intervals)",
        fc=GOLD_F, ec=GOLD_E, fs=8.0)
    arrow(ax, (2.6, 1.97), (3.4, 1.38), rad=-0.1)
    arrow(ax, (7.4, 1.97), (6.6, 1.38), rad=0.1)

    save(fig, "Fig_validation_protocol")


if __name__ == "__main__":
    methodology()
    validation()
