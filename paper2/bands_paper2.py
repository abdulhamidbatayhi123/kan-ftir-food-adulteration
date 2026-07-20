"""FTIR (mid-IR, cm-1) band assignments spanning all three Paper-#2 matrices: lipids (olive oil),
aqueous sugars/acids (fruit juice), and roasted-grain carbohydrates (coffee). Extends the lipid-only
`kanfood.bands` table.

Refs: Guillén & Cabo (1997); Rohman & Che Man (2010) [lipids]; Cebi et al. / Kucharska-Ambrożej
(2020) [juice sugars/acids]; Craig et al. (2018) / Reis et al. (2013) [coffee]."""
from kanfood.bands import BANDS as LIPID_BANDS

# (lo, hi), assignment, component  -- extra non-lipid bands appended to the lipid set.
EXTRA_BANDS = [
    ((3200, 3450), "O-H stretch (broad)", "Water / sugars / polyols"),
    ((1630, 1640), "O-H bending (water) / C=C", "Water (juice) / unsaturation"),
    ((1700, 1730), "C=O stretch (carboxylic acid)", "Organic acids (citric/malic)"),
    ((1410, 1420), "C-O / O-H of COO-", "Organic acids"),
    ((1200, 1260), "C-O / C-O-C stretch", "Sugars / esters"),
    ((1020, 1075), "C-O stretch", "Sugars (glucose/fructose/sucrose)"),
    ((990, 1010), "C-O / ring vibration", "Carbohydrates"),
    ((1500, 1560), "aromatic C=C / amide II", "Maillard / melanoidins (coffee)"),
    ((1350, 1370), "C-N / C-H", "Caffeine / trigonelline (coffee)"),
]

BANDS2 = list(LIPID_BANDS) + EXTRA_BANDS


def assign_band2(wavenumber: float) -> dict:
    for (lo, hi), assignment, component in BANDS2:
        if lo <= wavenumber <= hi:
            return {"assignment": assignment, "component": component}
    return {"assignment": "Unassigned", "component": "-"}
