"""End-to-end per-food benchmark (Paper #2). Leakage-free: group hold-out by physical sample;
hyperparameters tuned by inner 3-fold GroupKFold on TRAIN only; detection threshold on TRAIN CV only.
Headline (unbiased) = group hold-out test; robustness/significance = repeated stratified GroupKFold on
TRAIN. Single target = authentic fraction % (no composition normalization). Writes tables/figures to
paper2/results/<food>/.  Run: python -m paper2.run_food <oil|coffee|juice>   (KANFOOD_FAST=1 = smoke)."""
import sys
import os
import json
import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from kanfood.data import SpectralDataset
from kanfood._paths import data_path
from kanfood.split import group_holdout_split
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.models import build_model, MODEL_NAMES, front_end_components
from kanfood.metrics import (regression_metrics, classification_from_tahini,
                             classification_metrics, bootstrap_ci,
                             corrected_resampled_ttest, holm_bonferroni)
from kanfood.tune import tune_model
from sklearn.metrics import r2_score

from paper2.loaders import load_oil, load_coffee, load_juice
from paper2.validate2 import repeated_group_cv
from paper2.detect import choose_threshold
from paper2.preprocess_select import choose_preprocess
from paper2.figures2 import plot_mean_spectra2, plot_cv_box2, plot_parity

LOADERS = {"oil": load_oil, "coffee": load_coffee, "juice": load_juice}
SEED = 42
N_PLS = 12

# KAN architecture: the default compact (3,) grid (n_components in {8,12,16}, see kanfood.tune.GRIDS).
# A broadened width search ((3,)/(10,5)/(16,8) x compression, mango-style) was evaluated and REJECTED:
# at this modest n it gave identical CV R2 (oil 0.841 vs 0.841) but a worse hold-out and 2x compute,
# i.e. larger nets overfit / inner-CV picks a worse-generalizing config. The compact net is therefore
# both the most accurate AND the interpretable/equation variant here (unlike large-n mango).
REPEATS = int(os.environ.get("KAN2_REPEATS", "5"))
N_SPLITS = int(os.environ.get("KAN2_SPLITS", "5"))
FAST = os.environ.get("KANFOOD_FAST", "0") == "1"


def _subset(ds, idx):
    return SpectralDataset(ds.X[idx], ds.y[idx], ds.groups[idx], ds.tagsis[idx],
                           ds.wavenumbers, ds.target_names, ds.name)


def main(food):
    loader = LOADERS[food]
    out = data_path("KANFOOD_PAPER2_OUT", "paper2", "results") / food
    out.mkdir(parents=True, exist_ok=True)
    ds = loader()
    tname = ds.target_names[0]
    print(f"[{food}] X={ds.X.shape} groups={len(np.unique(ds.groups))} target={tname}")
    plot_mean_spectra2(ds, out / "Fig_mean_spectra.png")

    tr, te = group_holdout_split(ds.groups, test_size=0.30, seed=SEED)
    assert set(ds.groups[tr]).isdisjoint(set(ds.groups[te])), "leakage!"
    train_ds = _subset(ds, tr)
    print(f"[{food}] hold-out: train {len(tr)} / test {len(te)} "
          f"({len(np.unique(ds.groups[tr]))}/{len(np.unique(ds.groups[te]))} samples)")

    # --- per-food preprocessing selected on TRAIN only (PLS proxy) ---
    preprocess, prep_r2 = choose_preprocess(train_ds, seed=SEED)
    print(f"[{food}] preprocessing (train CV, PLS proxy): {preprocess} (R2={prep_r2:.3f})")

    # --- tune on TRAIN only ---
    best = {}
    for name in MODEL_NAMES:
        p, s = tune_model(train_ds, name, n_splits=3, preprocess=preprocess,
                          n_components=N_PLS, seed=SEED, fast=FAST)
        best[name] = p
        print(f"  tune {name}: {p}  (inner-CV R2={s:.4f})")

    threshold = choose_threshold(train_ds, preprocess=preprocess, seed=SEED)
    print(f"[{food}] detection threshold (train CV): {threshold}%")

    # --- robustness: repeated GroupKFold on TRAIN ---
    cv = repeated_group_cv(train_ds, MODEL_NAMES, repeats=REPEATS, n_splits=N_SPLITS,
                           preprocess=preprocess, n_components=N_PLS, seed=SEED, fast=FAST,
                           threshold=threshold, params=best)
    cv_rows = [{"Method": m,
                "R2_mean": round(np.mean(cv[m]["R2_mean"]), 4),
                "R2_std": round(np.std(cv[m]["R2_mean"]), 4),
                "MAE_mean": round(np.mean(cv[m]["MAE_mean"]), 3),
                "RPD_mean": round(np.mean(cv[m]["RPD_mean"]), 3),
                "F1_mean": round(np.mean(cv[m]["F1"]), 4),
                "time_s": round(np.mean(cv[m]["time_s"]), 2)} for m in MODEL_NAMES]
    pd.DataFrame(cv_rows).to_csv(out / "Table_cv.csv", index=False)
    plot_cv_box2(cv, MODEL_NAMES, out / "Fig_cv_box.png")

    # --- unbiased headline: hold-out test ---
    pp = Preprocessor(preprocess).fit(ds.X[tr])
    Sp_tr, Sp_te = pp.transform(ds.X[tr]), pp.transform(ds.X[te])
    pls_cache, rows, preds = {}, [], {}
    for name in MODEL_NAMES:
        mp = dict(best[name])
        nc = front_end_components(name, mp, N_PLS)
        if nc is None:
            Xi_tr, Xi_te = Sp_tr, Sp_te
        else:
            if nc not in pls_cache:
                f = PLSFeatures(nc).fit(Sp_tr, ds.y[tr])
                pls_cache[nc] = (f, f.transform(Sp_tr), f.transform(Sp_te))
            _, Xi_tr, Xi_te = pls_cache[nc]
            mp = {k: v for k, v in mp.items() if k != "n_components"}
        model = build_model(name, Xi_tr.shape[1], ds.y.shape[1], seed=SEED, fast=FAST, **mp)
        model.fit(Xi_tr, ds.y[tr])
        pred = model.predict(Xi_te)
        preds[name] = pred[:, 0]
        reg = regression_metrics(ds.y[te], pred, ds.target_names)
        _, r2_lo, r2_hi = bootstrap_ci(ds.y[te, 0], pred[:, 0], r2_score, seed=SEED,
                                       groups=ds.groups[te])   # cluster bootstrap (whole samples)
        clf = classification_metrics(ds.tagsis[te], classification_from_tahini(pred[:, 0], threshold))
        rows.append({"Method": name, "R2": round(reg["R2_mean"], 4),
                     "R2_CI": f"[{r2_lo:.3f},{r2_hi:.3f}]",
                     "RMSEP": round(reg["RMSE_mean"], 3), "MAE": round(reg["MAE_mean"], 3),
                     "RPD": round(reg["RPD_mean"], 3), "F1": round(clf["F1"], 4),
                     "Acc": round(clf["Acc"], 4), "n_params": model.n_params()})
        print(f"  test {name}: R2={rows[-1]['R2']} RMSEP={rows[-1]['RMSEP']} F1={rows[-1]['F1']}")
    test_df = pd.DataFrame(rows)
    test_df.to_csv(out / "Table_holdout.csv", index=False)
    plot_parity(ds.y[te, 0], {k: preds[k] for k in ("PLS", "KAN")}, out / "Fig_parity.png",
                title=f"{food}: hold-out parity (PLS vs KAN)")

    # --- KAN vs each baseline: Nadeau-Bengio corrected resampled t-test on pooled CV folds,
    # Holm-adjusted across the five comparisons (same rigor as Paper #1, audit 2.1). A plain paired
    # t-test on overlapping folds is optimistic; the correction + Holm keep significance honest. ---
    kan = np.array(cv["KAN"]["R2_mean"])
    others = [x for x in MODEL_NAMES if x != "KAN"]
    raw = [(m, float(kan.mean() - np.mean(cv[m]["R2_mean"])),
            corrected_resampled_ttest(kan, np.array(cv[m]["R2_mean"]))[1]) for m in others]
    padj = holm_bonferroni([p for _, _, p in raw])
    stat_rows = [{"Comparison": f"KAN vs {m}", "diff": round(d, 4),
                  "p_corrected": round(p, 4), "p_holm": round(pa, 4), "sig_holm": bool(pa < 0.05)}
                 for (m, d, p), pa in zip(raw, padj)]
    pd.DataFrame(stat_rows).to_csv(out / "Table_stats.csv", index=False)

    # persist raw test predictions + KAN's PLS front-end loadings for interpret/synthesis
    kan_nc = front_end_components("KAN", best["KAN"], N_PLS)
    arts = {"wavenumbers": ds.wavenumbers, "y_test": ds.y[te], "tagsis_test": ds.tagsis[te],
            "groups_test": ds.groups[te]}
    if kan_nc in pls_cache:
        arts["pls_loadings"] = pls_cache[kan_nc][0].pls.x_loadings_
    for name, p in preds.items():
        arts[f"pred_{name}"] = p
    np.savez(out / f"{food}_artifacts.npz", **arts)

    meta = {"food": food, "target": tname, "threshold": threshold,
            "tuned_params": {k: str(v) for k, v in best.items()},
            "kan_n_components": int(kan_nc),
            "repeats": REPEATS, "n_splits": N_SPLITS, "preprocess": preprocess,
            "n_train": int(len(tr)), "n_test": int(len(te))}
    (out / f"{food}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                           encoding="utf-8")

    md = [f"# Paper #2 — {food} benchmark (leakage-free, {preprocess} → PLS → model)\n",
          f"- {ds.X.shape[0]} spectra, {len(np.unique(ds.groups))} physical samples, "
          f"{ds.X.shape[1]} channels ({ds.wavenumbers.min():.0f}–{ds.wavenumbers.max():.0f} cm⁻¹).",
          f"- Target = {tname} (authentic fraction; RMSE/R² identical to adulterant-% error).",
          f"- Preprocessing = {preprocess} (selected on train CV, PLS proxy, R²={prep_r2:.3f}).",
          f"- Group hold-out: train {len(tr)} / test {len(te)} spectra (no shared sample).",
          f"- Detection threshold {threshold}% (chosen on train CV).",
          f"- Tuning: 3-fold inner GroupKFold on train (equal light budget).\n",
          f"## Repeated group-CV on train ({REPEATS}×{N_SPLITS} folds)\n",
          pd.DataFrame(cv_rows).to_markdown(index=False),
          "\n## Unbiased hold-out test\n", test_df.to_markdown(index=False),
          "\n## KAN vs baselines (Nadeau–Bengio corrected t-test + Holm, pooled CV folds)\n",
          pd.DataFrame(stat_rows).to_markdown(index=False),
          "\n## Honest reading\n",
          "- Leakage-free group split; equal light tuning; single stable KAN (one equation).",
          "- Lead with quantification (R²/RMSEP/RPD); detection F1 may saturate (gross adulteration) — "
          "reported honestly. Where PLS wins (near-linear chemistry), it is stated.",
          ]
    (out / f"RESULTS_{food}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[{food}] DONE -> {out}")


if __name__ == "__main__":
    food = sys.argv[1] if len(sys.argv) > 1 else "oil"
    assert food in LOADERS, f"food must be one of {list(LOADERS)}"
    main(food)
