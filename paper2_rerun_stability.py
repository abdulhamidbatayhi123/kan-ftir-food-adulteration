"""R1-C6: stability of the KAN explanation across random seeds, CV folds and preprocessing choices.

Uses the PAPER's pipeline: paper2/loaders.py, the published group hold-out (seed 42, 30%), the
per-food preprocessing, and the compact 8-component equation front-end (interpret_food.EQUATION_NC).
Preprocessing and PLS are fitted on the training partition ONLY; every reported R2 is on data the
model has not seen.

Reports exactly the three metrics the reviewer asked for:
  * frequency with which each variable survives pruning into the symbolic equation
  * top-k overlap of the intrinsic importance ranking across runs
  * Spearman rank correlation of the importance vectors across runs

Writes results_paper2/stability_seeds.csv, stability_folds.csv, stability_preproc.csv,
stability_summary.csv, symbolic_cost.csv
"""
import sys, os, itertools, warnings
import numpy as np
import pandas as pd
import torch
import sympy

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"C:\kan")
sys.path.insert(0, r"C:\kan")
os.environ.setdefault("KAN2_DIR", r"C:\Users\abdulhamid batayhi\Desktop\kan2")
warnings.filterwarnings("ignore")

from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import r2_score
from kanfood.data import SpectralDataset
from kanfood.split import group_holdout_split, stratified_group_kfold
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.interpret import fit_kan, silent, SYM_LIB
from paper2.loaders import load_oil, load_coffee, load_juice

OUT = "results_paper2"
SEED = 42
NC = 8                      # equation front-end, matches paper2/interpret_food.EQUATION_NC
LABEL = {"oil": "Olive oil", "coffee": "Coffee", "juice": "Fruit juice"}
FOODS = {"oil": (load_oil, "snv"), "coffee": (load_coffee, "snv"), "juice": (load_juice, "sg1")}
SEEDS = [42, 7, 13, 50, 100, 123, 777, 888, 999, 2024]
PREPROCS = ["snv", "sg1", "snv+sg1", "msc"]


def intrinsic_importance(m, nc):
    """Std of each learned univariate response swept over the spline domain (same as shap_compare)."""
    g = np.linspace(-1, 1, 80)
    v = np.zeros(nc)
    for k in range(nc):
        b = np.zeros((len(g), nc)); b[:, k] = g
        with torch.no_grad():
            v[k] = m(torch.tensor(b, dtype=torch.float32)).numpy()[:, 0].std()
    s = v.sum()
    return v / s if s > 0 else v


def kan_pred(m, sx, sy, Z):
    with torch.no_grad():
        return sy.inverse_transform(m(torch.tensor(sx.transform(Z), dtype=torch.float32)).numpy())[:, 0]


def one_run(Xtr, ytr, Xte, yte, prep, seed, nc=NC):
    """Fit -> importance -> prune -> symbolic. All fitting on train only; R2 on the held-out part."""
    pp = Preprocessor(prep).fit(Xtr)
    A, B = pp.transform(Xtr), pp.transform(Xte)
    f = PLSFeatures(nc).fit(A, ytr)
    Ztr, Zte = f.transform(A), f.transform(B)
    sx, sy = MinMaxScaler((-1, 1)), StandardScaler()
    Zs, ys = sx.fit_transform(Ztr), sy.fit_transform(ytr)
    m, dsd = fit_kan(Zs, ys, width_hidden=(3,), steps=250, seed=seed)
    imp = intrinsic_importance(m, nc)
    r2_spline = r2_score(yte[:, 0], kan_pred(m, sx, sy, Zte))
    r2_symb, sel = float("nan"), set()
    try:
        m = silent(lambda: m.prune())
        silent(lambda: m.fit(dsd, opt="Adam", steps=60, lr=0.005, lamb=0.001, batch=128))
        silent(lambda: m.auto_symbolic(lib=SYM_LIB))
        r2_symb = r2_score(yte[:, 0], kan_pred(m, sx, sy, Zte))
        expr = m.symbolic_formula(var=[sympy.Symbol(f"x_{i+1}") for i in range(nc)])[0][0]
        sel = {str(s) for s in expr.free_symbols}
    except Exception as e:
        print(f"      symbolic extraction failed: {e!r}", flush=True)
    return imp, r2_spline, r2_symb, sel


def topk_overlap(imps, k):
    """Mean pairwise |intersection|/k of the top-k index sets."""
    tops = [set(np.argsort(v)[::-1][:k]) for v in imps]
    pairs = [len(a & b) / k for a, b in itertools.combinations(tops, 2)]
    return float(np.mean(pairs)) if pairs else float("nan")


def mean_pairwise_spearman(imps):
    rs = [spearmanr(a, b).correlation for a, b in itertools.combinations(imps, 2)]
    rs = [r for r in rs if np.isfinite(r)]
    return float(np.mean(rs)) if rs else float("nan")


def subset(ds, idx):
    return SpectralDataset(ds.X[idx], ds.y[idx], ds.groups[idx], ds.tagsis[idx],
                           ds.wavenumbers, ds.target_names, ds.name)


def main():
    seed_rows, fold_rows, prep_rows, summ_rows, cost_rows = [], [], [], [], []
    for food, (loader, prep) in FOODS.items():
        ds = loader()
        tr, te = group_holdout_split(ds.groups, 0.30, SEED)
        Xtr, ytr, Xte, yte = ds.X[tr], ds.y[tr], ds.X[te], ds.y[te]
        print(f"\n{'='*70}\n{LABEL[food]}  (train {len(tr)} / hold-out {len(te)}, prep={prep})", flush=True)

        # ---- (a) across random seeds, published train/hold-out split ----
        imps, symb, spl, sels = [], [], [], []
        for s in SEEDS:
            imp, r2s, r2y, sel = one_run(Xtr, ytr, Xte, yte, prep, s)
            imps.append(imp); spl.append(r2s); symb.append(r2y); sels.append(sel)
            seed_rows.append({"Food": LABEL[food], "Seed": s,
                              "Spline_holdout_R2": round(r2s, 4),
                              "Symbolic_holdout_R2": round(r2y, 4),
                              "Selected_vars": " ".join(sorted(sel, key=lambda v: int(v.split('_')[1])))})
            print(f"  seed {s:>5}: spline R2={r2s:.4f}  symbolic R2={r2y:.4f}  "
                  f"vars={len(sel)}", flush=True)
        freq = {f"x_{i+1}": sum(f"x_{i+1}" in s for s in sels) for i in range(NC)}
        cost_rows.append({"Food": LABEL[food],
                          "Spline_R2_mean": round(float(np.mean(spl)), 4),
                          "Spline_R2_sd": round(float(np.std(spl)), 4),
                          "Symbolic_R2_mean": round(float(np.nanmean(symb)), 4),
                          "Symbolic_R2_sd": round(float(np.nanstd(symb)), 4),
                          "Cost_of_symbolic_conversion": round(float(np.mean(spl) - np.nanmean(symb)), 4)})

        # ---- (b) across CV folds (different training samples) ----
        train_ds = subset(ds, tr)
        folds = stratified_group_kfold(train_ds.groups, train_ds.tagsis, n_splits=5, seed=SEED)
        fimps = []
        for i, (a, b) in enumerate(folds, 1):
            imp, r2s, r2y, sel = one_run(train_ds.X[a], train_ds.y[a],
                                         train_ds.X[b], train_ds.y[b], prep, SEED)
            fimps.append(imp)
            fold_rows.append({"Food": LABEL[food], "Fold": i,
                              "Spline_R2": round(r2s, 4), "Symbolic_R2": round(r2y, 4)})
            print(f"  fold {i}: spline R2={r2s:.4f} symbolic R2={r2y:.4f}", flush=True)

        # ---- (c) across preprocessing choices ----
        pimps = []
        for pm in PREPROCS:
            imp, r2s, r2y, sel = one_run(Xtr, ytr, Xte, yte, pm, SEED)
            pimps.append(imp)
            prep_rows.append({"Food": LABEL[food], "Preprocessing": pm,
                              "Spline_holdout_R2": round(r2s, 4),
                              "Symbolic_holdout_R2": round(r2y, 4)})
            print(f"  prep {pm:8s}: spline R2={r2s:.4f}", flush=True)

        summ_rows.append({
            "Food": LABEL[food],
            "Top3_overlap_seeds": round(topk_overlap(imps, 3), 3),
            "Top5_overlap_seeds": round(topk_overlap(imps, 5), 3),
            "Spearman_seeds": round(mean_pairwise_spearman(imps), 3),
            "Top3_overlap_folds": round(topk_overlap(fimps, 3), 3),
            "Spearman_folds": round(mean_pairwise_spearman(fimps), 3),
            "Top3_overlap_preproc": round(topk_overlap(pimps, 3), 3),
            "Spearman_preproc": round(mean_pairwise_spearman(pimps), 3),
            "Selection_frequency_over_10_seeds": str(freq),
        })
        print(f"  -> top-3 overlap: seeds {topk_overlap(imps,3):.2f} | folds "
              f"{topk_overlap(fimps,3):.2f} | preproc {topk_overlap(pimps,3):.2f}", flush=True)

    pd.DataFrame(seed_rows).to_csv(f"{OUT}/stability_seeds.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(f"{OUT}/stability_folds.csv", index=False)
    pd.DataFrame(prep_rows).to_csv(f"{OUT}/stability_preproc.csv", index=False)
    pd.DataFrame(summ_rows).to_csv(f"{OUT}/stability_summary.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(f"{OUT}/symbolic_cost.csv", index=False)
    print("\n===== SUMMARY =====")
    print(pd.DataFrame(summ_rows).to_string(index=False))
    print("\n===== COST OF INTERPRETABILITY (spline vs symbolic, hold-out) =====")
    print(pd.DataFrame(cost_rows).to_string(index=False))


if __name__ == "__main__":
    main()
