"""Load the three Paper-#2 FTIR datasets into the shared `SpectralDataset` interface.

Design choices (see spec §4–5):
- `y` = the AUTHENTIC fraction (main-food %), single target. This makes the existing detection
  engine (`classification_from_tahini`, threshold scan) apply unchanged, and RMSE/R²/MAE/RPD are
  numerically identical to the adulterant-% error.
- `tagsis` (detection label) is DERIVED from composition (`authentic% < 100`), giving one consistent
  definition across foods and fixing rows with a blank flag.
- Rows with a non-numeric/NaN authentic value (e.g. coffee's 5 '…tekrar' reference scans) are dropped.
- `groups` = leakage-free physical-sample id via the per-food parser.
"""
import numpy as np
import pandas as pd

from kanfood.data import SpectralDataset, _parse_wavenumber
from kanfood._paths import data_path, first_existing
from paper2.parsers import oil_group_key, coffee_group_key, juice_group_key

# Resolve to the public-release layout (data/foods/) or the working-copy layout (data/kan2/)
# automatically; override with the KAN2_DIR environment variable.
KAN2_DIR = first_existing("KAN2_DIR", "data/foods", "data/kan2")


def _load_kan2(filename, sheet, header, authcol, adultcol, flagcol, keyfn, name, target_name,
               corrections=None):
    df = pd.read_excel(KAN2_DIR / filename, sheet_name=sheet, header=header)
    meta_names = {authcol, adultcol, flagcol}
    wl_cols, wns = [], []
    for j, c in enumerate(df.columns):
        if j == 0 or c in meta_names:            # col 0 = sample id; skip meta columns
            continue
        wn = _parse_wavenumber(c)
        if wn is not None and np.isfinite(wn):
            wl_cols.append(c)
            wns.append(wn)
    wns = np.asarray(wns, dtype=float)
    order = np.argsort(wns)
    wns = wns[order]

    auth = pd.to_numeric(df[authcol], errors="coerce")
    keep = auth.notna().to_numpy()               # drop reference/NaN-target rows
    df = df.loc[keep].reset_index(drop=True)
    auth = auth.loc[keep].reset_index(drop=True)

    X = df[wl_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)[:, order]
    y = auth.to_numpy(dtype=float).reshape(-1, 1)
    groups = df.iloc[:, 0].astype(str).map(keyfn).to_numpy()
    if corrections:                                  # documented per-food label corrections
        for gk, new_auth in corrections.items():
            y[groups == gk, 0] = new_auth
    tagsis = (y[:, 0] < 100).astype(int)
    return SpectralDataset(X, y, groups, tagsis, wns, [target_name], name=name)


def load_oil():
    return _load_kan2("zeytinyağı tağşiş.xlsx", "Sayfa7", 1,
                      "Zeytinyağı oranı", "Ayçiçek oranı", "Tağşiş var mı",
                      oil_group_key, "oil", "Olive oil %")


def load_coffee():
    return _load_kan2("Kahve_Tağşiş.xlsx", "Sayfa4", 0,
                      "Kahve oranı", "Malt unu oranı", "Tağşiş var mı?",
                      coffee_group_key, "coffee", "Coffee %")


# Documented data-cleaning correction (see docs/paper2_data_audit.md): the group 'p59' (brand 5,
# level 9) carried an orange-fraction of 65 % in the composition column, duplicating 'p57' (level 7)
# and leaving the 55 % level with only four brands while 65 % had six. The sample id encodes level 9
# = 55 %, and every one of the other 54 groups follows the '<brand><level>' scheme exactly, so the
# 65 % entry is an isolated composition-column slip; we restore it to the id-consistent 55 %.
JUICE_CORRECTIONS = {"p59": 55.0}


def load_juice():
    return _load_kan2("meyve suyu tağşiş.xlsx", "Sayfa2", 0,
                      "Portakal suyu oranı", "Elma suyu oranı", "Tağşiş var mı",
                      juice_group_key, "juice", "Orange juice %",
                      corrections=JUICE_CORRECTIONS)
