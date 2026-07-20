"""Two Paper-#1 deliverables ported to Paper #2: (i) the error-vs-concentration curve (KAN RMSE as a
function of adulteration level, with the IUPAC LOD marked as the reliable-detection floor) and (ii) the
detection confusion matrix on the independent hold-out. Uses the saved <food>_artifacts.npz (test
predictions, true values, detection labels) + the train-CV threshold from <food>_meta.json.
Writes Fig_error_vs_conc.png and Fig_confusion.png per food.
Run: python -m paper2.detection_lod_figs <oil|coffee|juice>   (no arg = all)"""
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from kanfood._paths import data_path
from kanfood.metrics import classification_from_tahini
from paper2 import figstyle

figstyle.apply()
FOODS = ["oil", "coffee", "juice"]
FOOD_LABEL = {"oil": "Olive oil", "coffee": "Coffee", "juice": "Fruit juice"}


def _meta(out, key, default=None):
    p = out / f"{out.name}_meta.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8")).get(key, default)
        except Exception:
            pass
    return default


def main(food):
    out = data_path("KANFOOD_PAPER2_OUT", "paper2", "results") / food
    arts = np.load(out / f"{food}_artifacts.npz", allow_pickle=True)
    yt = arts["y_test"][:, 0]            # authentic %
    pred = arts["pred_KAN"]              # authentic % (KAN)
    adult_true = np.round(100 - yt).astype(int)
    lod = None
    lp = out / "Table_lod.csv"
    if lp.exists():
        ld = pd.read_csv(lp).set_index("Method")
        if "KAN" in ld.index:
            lod = float(ld.loc["KAN", "LOD_pct"])

    # (i) error vs concentration (RMSE identical for authentic/adulterant fraction)
    levels = sorted(np.unique(adult_true))
    rmse = [float(np.sqrt(np.mean((pred[adult_true == L] - yt[adult_true == L]) ** 2)))
            for L in levels]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(levels, rmse, "o-", color="#8B5CF6", lw=2, label="KAN RMSE per level")
    if lod is not None:
        ax.axvline(lod, color="red", ls="--", lw=1.5, label=f"KAN LOD = {lod:.1f}%")
        ax.axvspan(min(levels), lod, color="red", alpha=0.06)
    ax.set_xlabel("Adulterant concentration (%)")
    ax.set_ylabel("Prediction RMSE (%)")
    ax.set_title(f"{FOOD_LABEL[food]}: KAN error vs adulteration level "
                 f"(LOD = reliable-detection floor)", loc="left", fontweight="bold")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); figstyle.save(fig, out / "Fig_error_vs_conc.png"); plt.close(fig)

    # (ii) detection confusion matrix on the hold-out
    thr = _meta(out, "threshold", 95.0)
    true_lab = arts["tagsis_test"].astype(int)
    pred_lab = classification_from_tahini(pred, thr)
    cm = confusion_matrix(true_lab, pred_lab, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Purples")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pure", "Adulterated"]); ax.set_yticklabels(["Pure", "Adulterated"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13, fontweight="bold")
    ax.set_title(f"{FOOD_LABEL[food]}: detection (hold-out, thr={thr:.1f}%)",
                 loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout(); figstyle.save(fig, out / "Fig_confusion.png"); plt.close(fig)
    print(f"[{food}] error-vs-conc + confusion written (LOD={lod}, levels={len(levels)})")


if __name__ == "__main__":
    foods = [sys.argv[1]] if len(sys.argv) > 1 else FOODS
    for f in foods:
        assert f in FOODS
        main(f)
