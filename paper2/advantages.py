"""Explicit demonstration of the KAN's advantages (Paper #2): a capability scorecard across all six
models and a parsimony/efficiency analysis (accuracy vs trainable parameters). These crystallise why
the KAN is the preferred model — competitive accuracy, fewest parameters, and the only learner that is
both intrinsically interpretable and yields a closed-form equation. Writes to paper2/results/summary/.
Run: python -m paper2.advantages"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from kanfood._paths import data_path
from kanfood.models import MODEL_NAMES
from paper2 import figstyle

figstyle.apply()
FOODS = ["oil", "coffee", "juice"]
ROOT = data_path("KANFOOD_PAPER2_OUT", "paper2", "results")

# Interpretability capabilities (from how each model works + this study's analyses).
# closed_form_equation, per-feature functional shape, intrinsic importance, needs post-hoc explainer.
CAPABILITY = {
    "PLS": ("Linear only", "Linear only", "Yes (coefficients)", "No (but linear)"),
    "SVM": ("No", "No", "No", "Yes"),
    "RF":  ("No", "No", "Partial (impurity)", "Yes"),
    "MLP": ("No", "No", "No", "Yes"),
    "CNN": ("No", "No", "No", "Yes"),
    "KAN": ("Yes (nonlinear)", "Yes (learned curves)", "Yes (edge functions)", "No"),
}


def main():
    out = ROOT / "summary"
    out.mkdir(parents=True, exist_ok=True)

    # gather mean CV R2 (across foods) and typical param count per model
    cvR2, params = {m: [] for m in MODEL_NAMES}, {m: [] for m in MODEL_NAMES}
    for food in FOODS:
        cv = pd.read_csv(ROOT / food / "Table_cv.csv").set_index("Method")
        ho = pd.read_csv(ROOT / food / "Table_holdout.csv").set_index("Method")
        for m in MODEL_NAMES:
            cvR2[m].append(cv.loc[m, "R2_mean"])
            p = ho.loc[m, "n_params"]
            if not pd.isna(p):
                params[m].append(int(p))

    rows = []
    for m in MODEL_NAMES:
        eq, curve, intr, post = CAPABILITY[m]
        pmean = int(np.mean(params[m])) if params[m] else None
        rows.append({"Model": m,
                     "Mean CV R²": round(float(np.mean(cvR2[m])), 3),
                     "Typical params": ("non-parametric" if pmean is None else pmean),
                     "Closed-form equation": eq,
                     "Per-feature functional shape": curve,
                     "Intrinsic importance": intr,
                     "Needs post-hoc explainer": post})
    df = pd.DataFrame(rows)
    df.to_csv(out / "Table_advantages.csv", index=False)
    print(df.to_string(index=False))

    # efficiency: mean CV R2 vs params (parametric models only), KAN highlighted
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for m in MODEL_NAMES:
        if not params[m]:
            continue
        x = float(np.mean(params[m])); y = float(np.mean(cvR2[m]))
        kan = (m == "KAN")
        ax.scatter(x, y, s=180 if kan else 90, zorder=3,
                   color="#8B5CF6" if kan else "#94A3B8",
                   edgecolor="black" if kan else "none", linewidth=1.5 if kan else 0)
        ax.annotate(m, (x, y), textcoords="offset points", xytext=(8, 6),
                    fontweight="bold" if kan else "normal", fontsize=10 if kan else 9)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Mean cross-validated R² (3 foods)")
    ax.set_title("Parsimony–accuracy efficiency: the KAN is competitive with the fewest parameters",
                 loc="left", fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    figstyle.save(fig, out / "Fig_efficiency.png")
    plt.close(fig)
    print(f"\nWrote {out}/Table_advantages.csv and Fig_efficiency.png")


if __name__ == "__main__":
    main()
