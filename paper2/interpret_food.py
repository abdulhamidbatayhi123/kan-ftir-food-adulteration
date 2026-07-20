"""Per-food KAN interpretability (Paper #2), single quantification target = authentic fraction %.
Mirrors kanfood.interpret_mango: compact (3,) B-spline KAN read off the SAME pipeline as the benchmark
(preprocessing + group hold-out from <food>_meta.json), giving a closed-form symbolic equation, an
accuracy-vs-complexity table, KAN-vs-linear-PLS response curves, PLS-component→FTIR-band chemistry, and
an IUPAC (3σ) limit of detection per model. Writes to paper2/results/<food>/.
Run: python -m paper2.interpret_food <oil|coffee|juice>"""
import sys
import json
import numpy as np
import pandas as pd
import torch
import sympy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from kanfood._paths import data_path
from kanfood.split import group_holdout_split
from kanfood.preprocess import Preprocessor
from kanfood.features import PLSFeatures
from kanfood.models import MODEL_NAMES
from kanfood.interpret import fit_kan, silent, SYM_LIB
from paper2.loaders import load_oil, load_coffee, load_juice
from paper2.bands_paper2 import BANDS2
from paper2 import figstyle

figstyle.apply()
LOADERS = {"oil": load_oil, "coffee": load_coffee, "juice": load_juice}
SEED = 42
EQUATION_NC = 8          # compact, readable equation (the accuracy<->interpretability dial)


def _meta(out, key, default):
    p = out / f"{out.name}_meta.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8")).get(key, default)
        except Exception:
            pass
    return default


def kan_pred(m, sx, sy, Z):
    with torch.no_grad():
        out = m(torch.tensor(sx.transform(Z), dtype=torch.float32)).numpy()
    return sy.inverse_transform(out)[:, 0]


def get_split(food, preprocess):
    ds = LOADERS[food]()
    tr, te = group_holdout_split(ds.groups, 0.30, SEED)
    pp = Preprocessor(preprocess).fit(ds.X[tr])
    return ds, tr, te, pp.transform(ds.X[tr]), pp.transform(ds.X[te])


def complexity_table(Sp_tr, ytr, Sp_te, yte, out):
    rows = []
    for n in (5, 8, 12):
        plsf = PLSFeatures(n).fit(Sp_tr, ytr)
        Ztr, Zte = plsf.transform(Sp_tr), plsf.transform(Sp_te)
        sx, sy = MinMaxScaler((-1, 1)), StandardScaler()
        Zs, ys = sx.fit_transform(Ztr), sy.fit_transform(ytr)
        m, _ = fit_kan(Zs, ys, width_hidden=(3,), steps=200)
        rows.append({"n_PLS_components": n,
                     "compact_KAN_test_R2": round(r2_score(yte[:, 0], kan_pred(m, sx, sy, Zte)), 4)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "Table_complexity.csv", index=False)
    return df


def extract_equation(Sp_tr, ytr, Sp_te, yte, n, out, food):
    plsf = PLSFeatures(n).fit(Sp_tr, ytr)
    Ztr, Zte = plsf.transform(Sp_tr), plsf.transform(Sp_te)
    sx, sy = MinMaxScaler((-1, 1)), StandardScaler()
    Zs, ys = sx.fit_transform(Ztr), sy.fit_transform(ytr)
    m, dsd = fit_kan(Zs, ys, width_hidden=(3,), steps=250)
    r2_spline = r2_score(yte[:, 0], kan_pred(m, sx, sy, Zte))
    eq_text, eq_latex, r2_symb = "(extraction failed)", "", float("nan")
    try:
        m = silent(lambda: m.prune())
        silent(lambda: m.fit(dsd, opt="Adam", steps=60, lr=0.005, lamb=0.001, batch=128))
        silent(lambda: m.auto_symbolic(lib=SYM_LIB))
        r2_symb = r2_score(yte[:, 0], kan_pred(m, sx, sy, Zte))
        vars_ = [sympy.Symbol(f"x_{i+1}") for i in range(n)]
        expr = m.symbolic_formula(var=vars_)[0][0]
        try:
            from kan.utils import ex_round
            expr = ex_round(expr, 3)
        except Exception:
            pass
        eq_text, eq_latex = str(expr), sympy.latex(expr)
    except Exception as e:
        eq_text = f"symbolic extraction failed: {e!r}"
    (out / "equation.txt").write_text(
        f"KAN {food} equation (standardized authentic-fraction output) vs PLS scores x_1..x_{n}\n"
        f"spline-KAN test R2 = {r2_spline:.4f}\nsymbolic-KAN test R2 = {r2_symb:.4f}\n\n"
        f"{eq_text}\n\nLaTeX:\n{eq_latex}\n", encoding="utf-8")
    return r2_spline, r2_symb, eq_text


def fig_response_vs_pls(Sp_tr, ytr, n, out, food):
    plsf = PLSFeatures(n).fit(Sp_tr, ytr)
    Ztr = plsf.transform(Sp_tr)
    sx, sy = MinMaxScaler((-1, 1)), StandardScaler()
    Zs, ys = sx.fit_transform(Ztr), sy.fit_transform(ytr)
    m, _ = fit_kan(Zs, ys, width_hidden=(3,), steps=250)
    lin = LinearRegression().fit(Zs, ys[:, 0])
    g = np.linspace(-1, 1, 120)
    ncol, nrow = 4, int(np.ceil(n / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for i in range(n):
        base = np.zeros((len(g), Zs.shape[1]))
        base[:, i] = g
        with torch.no_grad():
            ko = m(torch.tensor(base, dtype=torch.float32)).numpy()[:, 0]
        kc = ko - ko[len(g) // 2]
        lc = lin.coef_[i] * g
        ax = axes[i]
        ax.plot(g, lc, color="#3B82F6", ls="--", lw=1.5, label="Linear (PLS) effect")
        ax.plot(g, kc, color="#8B5CF6", lw=2.0, label="KAN learned function")
        ax.set_title(f"PLS $x_{{{i+1}}}$ (nonlin dev={np.max(np.abs(kc-lc)):.2f})", fontsize=9)
        ax.axhline(0, color="0.7", lw=0.6)
        ax.grid(alpha=0.3)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    axes[0].legend(loc="best", fontsize=7, frameon=False)
    fig.suptitle(f"{food}: KAN learned response per latent variable vs linear PLS effect",
                 fontweight="bold")
    fig.tight_layout()
    figstyle.save(fig, out / "Fig_response.png")
    plt.close(fig)


def fig_component_chemistry(Sp_tr, ytr, wn, n, out, food, top=3):
    plsf = PLSFeatures(n).fit(Sp_tr, ytr)
    load = plsf.pls.x_loadings_
    fig, ax = plt.subplots(figsize=(9, 5))
    for k in range(min(top, n)):
        ax.plot(wn, load[:, k], lw=1.1, label=f"PLS component $x_{{{k+1}}}$")
    for (lo, hi), assignment, _ in BANDS2:
        c = (lo + hi) / 2
        if wn.min() <= c <= wn.max():
            ax.axvline(c, color="0.85", ls=":", lw=0.6, zorder=0)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.invert_xaxis()
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("PLS loading")
    ax.set_title(f"{food}: the equation's variables map to FTIR chemistry", loc="left",
                 fontweight="bold")
    ax.legend(frameon=False)
    figstyle.save(fig, out / "Fig_chemistry.png")
    plt.close(fig)


def lod_table(out):
    """IUPAC 3σ limit of detection per model (in adulterant %): LOD = 3.3·σ/S from predicted-vs-true
    on the hold-out (σ = residual SD, S = slope). LOQ = 10·σ/S."""
    arts_path = out / f"{out.name}_artifacts.npz"
    if not arts_path.exists():
        return None
    arts = np.load(arts_path, allow_pickle=True)
    yt = arts["y_test"][:, 0]
    rows = []
    for name in MODEL_NAMES:
        key = f"pred_{name}"
        if key not in arts:
            continue
        yp = arts[key]
        s, b = np.polyfit(yt, yp, 1)
        sigma = float(np.std(yp - (s * yt + b), ddof=2))
        lod = 3.3 * sigma / abs(s) if s != 0 else float("nan")
        loq = 10.0 * sigma / abs(s) if s != 0 else float("nan")
        rows.append({"Method": name, "slope": round(float(s), 3), "sigma": round(sigma, 3),
                     "LOD_pct": round(lod, 2), "LOQ_pct": round(loq, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "Table_lod.csv", index=False)
    return df


def main(food):
    out = data_path("KANFOOD_PAPER2_OUT", "paper2", "results") / food
    preprocess = _meta(out, "preprocess", "snv")
    print(f"[{food}] interpretability (preprocess={preprocess}, equation n_components={EQUATION_NC})")
    ds, tr, te, Sp_tr, Sp_te = get_split(food, preprocess)
    ytr, yte = ds.y[tr], ds.y[te]

    print(complexity_table(Sp_tr, ytr, Sp_te, yte, out).to_string(index=False))
    r2s, r2sym, eq = extract_equation(Sp_tr, ytr, Sp_te, yte, EQUATION_NC, out, food)
    print(f"[{food}] equation: spline R2={r2s:.4f}, symbolic R2={r2sym:.4f}")
    fig_response_vs_pls(Sp_tr, ytr, EQUATION_NC, out, food)
    fig_component_chemistry(Sp_tr, ytr, ds.wavenumbers, EQUATION_NC, out, food)
    lod = lod_table(out)
    if lod is not None:
        print(lod.to_string(index=False))
    print(f"[{food}] interpretability assets -> {out}")


if __name__ == "__main__":
    food = sys.argv[1] if len(sys.argv) > 1 else "oil"
    assert food in LOADERS, f"food must be one of {list(LOADERS)}"
    main(food)
