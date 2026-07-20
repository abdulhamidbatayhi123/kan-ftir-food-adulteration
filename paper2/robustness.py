"""Robustness of the Paper-#2 benchmark to the data split: refit every model with its canonical
tuned configuration across N independent group hold-out splits (different seeds) and report the
hold-out R² distribution per model per food. Answers the reviewer question "does the headline depend
on one lucky split?" at this modest n. Writes Table_robustness.csv + Fig_robustness.png per food and
a combined paper2/results/summary/Table_robustness_all.csv.
Run: python -m paper2.robustness   (all foods)"""
import sys
import json
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from kanfood._paths import data_path
from kanfood.split import group_holdout_split
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.models import build_model, MODEL_NAMES, front_end_components
from kanfood.metrics import regression_metrics
from paper2.loaders import load_oil, load_coffee, load_juice
from paper2 import figstyle

figstyle.apply()
LOADERS = {"oil": load_oil, "coffee": load_coffee, "juice": load_juice}
N_PLS = 12
SEEDS = list(range(1, 11))   # 10 independent group hold-out splits


def _holdout_r2(ds, tuned, preprocess, seed):
    tr, te = group_holdout_split(ds.groups, 0.30, seed)
    pp = Preprocessor(preprocess).fit(ds.X[tr])
    Sp_tr, Sp_te = pp.transform(ds.X[tr]), pp.transform(ds.X[te])
    cache, out = {}, {}
    for name in MODEL_NAMES:
        mp = dict(tuned[name]); nc = front_end_components(name, mp, N_PLS)
        if nc is None:
            Xi_tr, Xi_te = Sp_tr, Sp_te
        else:
            if nc not in cache:
                f = PLSFeatures(nc).fit(Sp_tr, ds.y[tr])
                cache[nc] = (f.transform(Sp_tr), f.transform(Sp_te))
            Xi_tr, Xi_te = cache[nc]; mp = {k: v for k, v in mp.items() if k != "n_components"}
        m = build_model(name, Xi_tr.shape[1], ds.y.shape[1], seed=42, **mp); m.fit(Xi_tr, ds.y[tr])
        out[name] = regression_metrics(ds.y[te], m.predict(Xi_te), ds.target_names)["R2_mean"]
    return out


def main():
    root = data_path("KANFOOD_PAPER2_OUT", "paper2", "results")
    combined = []
    for food, loader in LOADERS.items():
        out = root / food
        meta = json.loads((out / f"{food}_meta.json").read_text(encoding="utf-8"))
        tuned = {k: ast.literal_eval(v) for k, v in meta["tuned_params"].items()}
        ds = loader()
        per_seed = {m: [] for m in MODEL_NAMES}
        for s in SEEDS:
            r = _holdout_r2(ds, tuned, meta["preprocess"], s)
            for m in MODEL_NAMES:
                per_seed[m].append(r[m])
        rows = [{"food": food, "model": m,
                 "mean_R2": round(float(np.mean(per_seed[m])), 4),
                 "std_R2": round(float(np.std(per_seed[m])), 4),
                 "min_R2": round(float(np.min(per_seed[m])), 4),
                 "max_R2": round(float(np.max(per_seed[m])), 4)} for m in MODEL_NAMES]
        df = pd.DataFrame(rows)
        df.to_csv(out / "Table_robustness.csv", index=False)
        combined.extend(rows)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot([per_seed[m] for m in MODEL_NAMES], tick_labels=MODEL_NAMES, patch_artist=True)
        ax.set_ylabel("Hold-out R² across 10 group splits")
        ax.set_title(f"{food}: hold-out R² robustness over 10 independent group splits",
                     loc="left", fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout(); figstyle.save(fig, out / "Fig_robustness.png"); plt.close(fig)
        pd.DataFrame({m: per_seed[m] for m in MODEL_NAMES}).to_csv(
            out / "Table_robustness_perseed.csv", index=False)   # cheap figure regen later
        kan = df[df.model == "KAN"].iloc[0]
        print(f"[{food}] KAN hold-out R2 over {len(SEEDS)} splits: "
              f"{kan['mean_R2']:.3f} ± {kan['std_R2']:.3f} (min {kan['min_R2']:.3f}, max {kan['max_R2']:.3f})")
    pd.DataFrame(combined).to_csv(root / "summary" / "Table_robustness_all.csv", index=False)
    print("\nWrote per-food Table_robustness.csv + Fig_robustness.png and summary/Table_robustness_all.csv")


if __name__ == "__main__":
    main()
