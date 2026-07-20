# FTIR food-adulteration datasets (data dictionary)

Three self-collected ATR–FTIR datasets accompanying the paper *An interpretable Kolmogorov–Arnold
network for FTIR detection and quantification of adulteration across diverse food matrices* (Foods,
MDPI). Released under **CC-BY-4.0** (see `LICENSE-DATA`).

## Acquisition

All spectra were recorded on a **Bruker Tensor 27** FTIR spectrometer with an **ATR** accessory,
at **4 cm⁻¹** resolution over **4000–600 cm⁻¹** with **16 scans** per spectrum. Each raw file stores
**1762 spectral channels** (the ATR working range ≈ 3996–600 cm⁻¹, ~1.9 cm⁻¹ spacing).

## Files

| File | Food | Adulterant | Sheet | Header row |
|------|------|-----------|-------|:----------:|
| `zeytinyağı tağşiş.xlsx` | olive oil | sunflower oil | `Sayfa7` | 2nd |
| `Kahve_Tağşiş.xlsx` | roasted coffee | malt flour | `Sayfa4` | 1st |
| `meyve suyu tağşiş.xlsx` | orange juice | apple juice | `Sayfa2` | 1st |

(Turkish: *tağşiş* = adulteration; *zeytinyağı* = olive oil; *kahve* = coffee; *meyve suyu* = fruit
juice; *oranı* = ratio/percentage; *Ayçiçek* = sunflower; *Malt unu* = malt flour; *Elma* = apple;
*Portakal* = orange.)

## Columns

Each sheet has, left to right:

1. **Sample identifier** (column 0) — the physical-sample id (see the ID scheme below).
2. **Authentic-fraction %** — the main-food percentage (e.g. *Zeytinyağı oranı*, *Kahve oranı*,
   *Portakal suyu oranı*). This is the regression target `y`.
3. **Adulterant %** — the adulterant percentage (sums to 100 % with the authentic fraction).
4. **Adulteration flag** (*Tağşiş var mı* — "is it adulterated?").
5. **1762 wavenumber columns** — absorbance at each cm⁻¹ channel (stored high→low).

Design levels: olive oil = authentic 70–100 % (adulterant 0–30 % in 3 % steps, 11 levels); coffee and
juice = authentic 50–100 % (adulterant 0–50 % in 5 % steps, 11 levels). Five brands per food × 11
preparations = **55 physical samples per food**.

## Physical-sample identifier scheme (for leakage-free grouping)

Replicate scans of one blend are far more similar to each other than to other samples, so **all
validation groups by physical sample** — replicate scans of one blend are never split across train and
test. The group key is derived from the sample identifier by `paper2/parsers.py`:

- **Olive oil** — ids are `<brand><level>_<rep>` (brand 1–5; level 1 = 100 % … 11 = 70 %). The group
  key strips the replicate suffix.
- **Coffee** — ids are `<brand>.kahve<level>`; the group key strips the trailing replicate index.
- **Fruit juice** — ids are `p<brand><level>`; the group key is `p` + brand + level.

## Known data quirks and the cleaning applied (for full transparency)

The loaders (`paper2/loaders.py`, `paper2/parsers.py`) apply the following documented, deterministic
cleaning so that grouping is leakage-free and labels are consistent:

- **Olive oil — appended authentic block.** The extra authentic-oil scans collected to balance the
  dataset were recorded under a separate `Z1…Z5` identifier convention (`Z` = *Zeytinyağı*) in addition
  to the main `<brand>1_<rep>` pure-oil ids. `Z<k>` is the same physical sample as pure-oil brand `k`,
  so the two are merged into one group; this yields the intended 55 groups and ≈20 spectra per
  authentic sample.
- **Olive oil — a re-scan** with a doubly-suffixed id (`18_5_2`) is mapped back to its blend so it is
  not split into a spurious singleton group.
- **Coffee — reference scans.** Five acquisitions labelled `…tekrar` ("repeat") carry no composition
  value and are dropped by the loader.
- **Fruit juice — one mislabelled sample.** Sample `p59` (brand 5, level 9 → authentic 55 %) is
  recorded in the raw sheet with an authentic value of 65 %, duplicating `p57`; the loader relabels it
  to 55 % to match its identifier and restore five brands at each level. *(This single correction is
  documented here and in the code; users preferring the raw label can disable it in the loader.)*

Everything else is used exactly as recorded. Rows with a non-numeric authentic value are dropped.
