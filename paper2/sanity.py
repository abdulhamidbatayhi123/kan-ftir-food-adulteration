"""One-shot data-sanity report for the three Paper-#2 datasets: shapes, group counts, class balance,
composition levels, and a mean-spectra figure per food. Writes paper2/results/<food>/Fig_sanity_spectra.png
and paper2/results/summary/SANITY.md. Run: python -m paper2.sanity"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from kanfood._paths import data_path
from paper2.loaders import load_oil, load_coffee, load_juice
from paper2.figures2 import plot_mean_spectra2

OUT = data_path("KANFOOD_PAPER2_OUT", "paper2", "results")
LOADERS = {"oil": load_oil, "coffee": load_coffee, "juice": load_juice}


def main():
    rows = []
    for food, loader in LOADERS.items():
        ds = loader()
        (OUT / food).mkdir(parents=True, exist_ok=True)
        plot_mean_spectra2(ds, OUT / food / "Fig_sanity_spectra.png")
        levels = sorted(np.unique(ds.y[:, 0]).tolist())
        rows.append({
            "food": food, "scans": ds.X.shape[0], "channels": ds.X.shape[1],
            "groups": len(np.unique(ds.groups)),
            "cm1_min": round(float(ds.wavenumbers.min()), 1),
            "cm1_max": round(float(ds.wavenumbers.max()), 1),
            "pure_n": int((ds.tagsis == 0).sum()), "adult_n": int((ds.tagsis == 1).sum()),
            "auth_levels": str(levels),
        })
        print(f"{food}: X={ds.X.shape} groups={rows[-1]['groups']} "
              f"pure/adult={rows[-1]['pure_n']}/{rows[-1]['adult_n']}")
    df = pd.DataFrame(rows)
    (OUT / "summary").mkdir(parents=True, exist_ok=True)
    md = ["# Paper #2 — Data Sanity\n", df.drop(columns=["auth_levels"]).to_markdown(index=False),
          "\n## Authentic-fraction levels\n",
          *[f"- **{r['food']}**: {r['auth_levels']}" for r in rows]]
    (OUT / "summary" / "SANITY.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {OUT/'summary'/'SANITY.md'} and per-food Fig_sanity_spectra.png")


if __name__ == "__main__":
    main()
