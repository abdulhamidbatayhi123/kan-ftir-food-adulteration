"""Build the revised MDPI manuscript for foods-4481855 from the submitted .docx.

Works on the original submission in place-preserving fashion: every edit is applied through
python-docx against the real MDPI styles, so the template formatting survives. All new or changed
text is coloured dark red so editors and reviewers can see the changes.

Output: foods-4481855_REVISED_v2.docx
"""
import sys, os, copy, re
sys.stdout.reconfigure(encoding="utf-8")

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.enum.text import WD_ALIGN_PARAGRAPH

SRC = r"C:\Users\abdulhamid batayhi\Desktop\kan2\foods-4481855.docx"
DST = r"C:\Users\abdulhamid batayhi\Desktop\kan2\foods-4481855_REVISED_v2.docx"
FIG = r"C:\kan\results_paper2"
RED = RGBColor(0xC0, 0x00, 0x00)

doc = docx.Document(SRC)


# ----------------------------------------------------------------- helpers
def paras():
    return [Paragraph(c, doc) for c in doc.element.body.iterchildren()
            if c.tag.endswith('}p')]


def find(prefix, nth=0):
    """Paragraph whose text starts with `prefix` (whitespace-normalised)."""
    hits = [p for p in paras() if re.sub(r"\s+", " ", p.text).strip().startswith(prefix)]
    if not hits:
        raise LookupError(f"not found: {prefix!r}")
    return hits[nth]


def _style_run(r, red):
    r.font.name = "Palatino Linotype"
    if red:
        r.font.color.rgb = RED


def set_text(par, text, red=True):
    """Replace a paragraph's text, keeping its style."""
    for r in list(par.runs):
        r._element.getparent().remove(r._element)
    _style_run(par.add_run(text), red)
    return par


def new_par_after(anchor, text, style="MDPI_3.1_text", red=True):
    p = doc.add_paragraph(style=style)
    _style_run(p.add_run(text), red)
    anchor._p.addnext(p._p)
    return p


def new_pars_after(anchor, texts, style="MDPI_3.1_text", red=True):
    last = anchor
    for t in texts:
        last = new_par_after(last, t, style, red)
    return last


def image_after(anchor, path, width_in=6.1):
    p = doc.add_paragraph(style="MDPI_5.2_figure")
    p.add_run().add_picture(path, width=Inches(width_in))
    anchor._p.addnext(p._p)
    return p


def caption_after(anchor, text, red=True):
    p = doc.add_paragraph(style="MDPI_5.1_figure_caption")
    r = p.add_run(text)
    _style_run(r, red)
    return_p = p
    anchor._p.addnext(p._p)
    return return_p


TBL_TEMPLATE = None


def table_after(anchor, header, rows, caption, red=True, widths=None):
    """Caption paragraph + a three-line MDPI-style table inserted after `anchor`."""
    cap = doc.add_paragraph(style="MDPI_4.1.1_one_table_caption"
                            if "MDPI_4.1.1_one_table_caption" in [s.name for s in doc.styles]
                            else "MDPI_4.1_table_caption")
    cr = cap.add_run(caption)
    _style_run(cr, red)
    anchor._p.addnext(cap._p)

    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = TBL_TEMPLATE.style
    t.autofit = True
    # copy the borders/look of the template table
    tblPr = t._tbl.tblPr
    src_tblPr = TBL_TEMPLATE._tbl.tblPr
    for child in list(tblPr):
        tblPr.remove(child)
    for child in src_tblPr:
        tblPr.append(copy.deepcopy(child))

    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        p = c.paragraphs[0]
        p.style = doc.styles["MDPI_4.2_table_body"]
        r = p.add_run(h)
        r.bold = True
        _style_run(r, red)
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]
            p = c.paragraphs[0]
            p.style = doc.styles["MDPI_4.2_table_body"]
            _style_run(p.add_run(str(v)), red)
    cap._p.addnext(t._tbl)
    return t


# capture a template table for styling
TBL_TEMPLATE = Table([c for c in doc.element.body.iterchildren() if c.tag.endswith('}tbl')][1], doc)

log = []
def step(msg):
    log.append(msg)
    print("  " + msg, flush=True)


# ================================================================= ABSTRACT
ABSTRACT = (
    "Abstract: Economically motivated adulteration of olive oil, coffee and fruit juice is a "
    "persistent food-fraud problem for which Fourier-transform infrared (FTIR) spectroscopy with "
    "chemometrics offers rapid screening. Linear partial least squares (PLS) is interpretable but "
    "cannot capture non-linear mixing, whereas neural networks improve flexibility at the cost of "
    "becoming black boxes. We evaluated a Kolmogorov–Arnold network (KAN), which places learnable "
    "univariate functions on its edges and is therefore intrinsically interpretable, against PLS, "
    "support-vector regression, random forests, a multilayer perceptron and a one-dimensional "
    "convolutional network on three attenuated total reflectance (ATR)–FTIR datasets (olive oil + "
    "sunflower oil, coffee + malt flour, and orange juice + apple juice; approximately 350, 400 and "
    "400 spectra, respectively). All models were compared under identical, leakage-free validation "
    "that splits spectra by physical sample. The compact KAN was consistently competitive: "
    "cross-validated coefficients of determination were 0.86 (olive oil), 0.93 (coffee) and 0.69 "
    "(fruit juice), statistically indistinguishable from the strongest baseline on the harder "
    "olive-oil and fruit-juice matrices, while using 580–1060 parameters. KAN additionally yielded "
    "closed-form symbolic equations whose variables mapped to recognised vibrational bands, and its "
    "intrinsic feature importance agreed with post-hoc SHapley Additive exPlanations (SHAP) "
    "attribution (Spearman ρ = 0.86–0.90). Symbolic conversion cost no accuracy on any matrix. We "
    "also report the boundaries of the approach: PLS remained the strongest model where the "
    "chemistry is linear (coffee); the multilayer perceptron was numerically strongest on fruit "
    "juice, whose symbolic equation is also the weakest (held-out R² = 0.47–0.75 across random "
    "seeds); a parameter-matched multilayer perceptron matched the KAN's accuracy, so parsimony "
    "alone is not the advantage; and under leave-one-brand-out validation every model degraded, "
    "with the KAN additionally showing run-to-run instability on unseen brands. Within these "
    "bounds, the results position the KAN as a promising, compact and intrinsically interpretable "
    "alternative for FTIR-based food-authenticity screening under controlled multi-matrix "
    "conditions, rather than as a method ready for routine deployment."
)
set_text(find("Abstract:"), ABSTRACT)
step("abstract rewritten (R1-C1, R3-C1)")

# ============================================================= INTRODUCTION
kan_par = find("The Kolmogorov–Arnold network (KAN) targets exactly this trade-off")
new_par_after(kan_par,
    "Kolmogorov–Arnold networks have begun to appear in spectroscopic analysis over the last two "
    "years. Radial-basis-function variants have been applied to near-infrared prediction of coal "
    "calorific value [23], and KAN modules have been combined with convolutional and recurrent "
    "backbones for surface-enhanced Raman cancer screening [24], Raman diagnosis of membranous "
    "glomerulonephritis [25] and laser-tweezers Raman identification of bacterial spores [26]. In "
    "these studies the KAN functions chiefly as a predictive component — often hybridised with "
    "another architecture, or with the B-spline bases replaced by radial basis functions — and no "
    "closed-form equation is extracted or chemically interpreted. To our knowledge the architecture "
    "has not been evaluated for mid-infrared food-authenticity analysis, and its intrinsic "
    "interpretability has not been exploited in that setting.")
step("intro: KAN-in-spectroscopy paragraph added with refs 23–26 (R3-C2)")

here_par = find("Here we assess whether")
gap = doc.add_paragraph(style="MDPI_3.1_text")
_style_run(gap.add_run(
    "Existing FTIR food-authentication models face a structural trade-off. Linear calibration "
    "models such as PLS are interpretable precisely because their regression coefficients map back "
    "onto wavenumbers and hence onto vibrational bands, but they cannot represent non-linear "
    "spectrum–composition relationships. The flexible alternatives — support-vector regression, "
    "random forests, multilayer perceptrons and one-dimensional convolutional networks — recover "
    "that flexibility but expose no functional form, so any explanation must be reconstructed after "
    "the fact by an external attributor such as SHapley Additive exPlanations (SHAP) [10]. The "
    "element missing from this literature is therefore not the KAN as such: it is a calibration "
    "model that is simultaneously non-linear and intrinsically interpretable, evaluated across "
    "chemically distinct food matrices under a validation protocol that does not leak replicate "
    "scans between training and test partitions. The Kolmogorov–Arnold network is not introduced "
    "here; it was proposed by Liu et al. [11]. Our contribution is its first systematic evaluation "
    "in this setting: a benchmark against five established calibration models under one "
    "leakage-free protocol, on three newly collected and chemically distinct matrices, together "
    "with the extraction, stability assessment and chemical interpretation of the resulting "
    "symbolic equations."), True)
here_par._p.addprevious(gap._p)
step("intro: gap + novelty statement inserted (R1-C2, R1-C3)")

# ==================================================================== 2.1
prep_par = find("For olive oil, adulterated samples were prepared")
new_par_after(prep_par,
    "[CONFIRM — to be completed by the authors before submission] The five commercial brands of "
    "each product were purchased from [retail channel] in Istanbul, Türkiye, during [month/year]; "
    "all products were within their labelled shelf life at the time of measurement. The adulterants "
    "(refined sunflower oil, malt flour and apple juice) were obtained from [source]. Blends were "
    "prepared [volumetrically for olive oil and fruit juice using [instrument, tolerance]; "
    "gravimetrically for coffee using [balance, readability]], homogenised by [method] for "
    "[duration], and prepared and measured at [temperature]. Spectra were recorded [interval] after "
    "preparation. The ATR crystal ([crystal material]) was cleaned with [solvent/procedure] and a "
    "background spectrum was recorded between samples.")
step("2.1: provenance paragraph inserted with [CONFIRM] fields (R2-C1)")

# ==================================================================== 2.2
ds_par = find("The three datasets are summarised in Table 1")
new_par_after(ds_par,
    "Five brands do not characterise the full spectral variability of these commodities, and we do "
    "not claim otherwise; Section 3.5 quantifies how far the calibrations transfer to a brand that "
    "was not seen in training. What the design does support is the question this study asks. Five "
    "brands blended at eleven composition levels yield 55 independent physical samples per matrix, "
    "and because the physical sample is the splitting unit, every reported performance estimate "
    "requires a model to generalise to blends it has never seen rather than to interpolate between "
    "correlated replicate scans of a blend it has. Within that scope the comparison between the six "
    "calibration models is controlled and fair; outside it — across brands, origins, seasons, "
    "batches and instruments — it is not yet established.")
step("2.2: five-brand justification inserted (R3-C3)")

# Table 1 footnote
tbl1 = [c for c in doc.element.body.iterchildren() if c.tag.endswith('}tbl')][1]
foot = doc.add_paragraph(style="MDPI_4.3_table_footer")
_style_run(foot.add_run("SNV = standard normal variate transformation; SG1 = first-derivative "
                        "Savitzky–Golay filter."), True)
tbl1.addnext(foot._p)
step("Table 1: SNV/SG1 footnote added (R3-C1)")

# ==================================================================== 2.3
set_text(find("Preprocessing was selected per matrix"),
    "Preprocessing was selected per matrix on the training data only, using a PLS proxy under the "
    "same grouped cross-validation used for model selection, to avoid any information leakage. The "
    "candidates were the standard normal variate transformation (SNV) [5], a first-derivative "
    "Savitzky–Golay filter (SG1) [6], their combination (SNV+SG1), and multiplicative scatter "
    "correction (MSC). SNV was selected for olive oil and coffee. For fruit juice, whose spectra "
    "are dominated by a strong, sloping water background, SNV alone left the calibration unstable "
    "and SG1 was selected instead; this is consistent with the established role of derivative "
    "preprocessing in suppressing baseline effects in aqueous matrices. Section 3.6 reports an "
    "explicit preprocessing ablation that confirms each of these selections.")
step("2.3: SNV/SG1/MSC expanded at first use (R3-C1)")

# ==================================================================== 2.4
models_par = find("Six models were compared")
set_text(models_par,
    "Six models were compared. PLS regression [4] and a one-dimensional convolutional neural "
    "network [9] were applied to the full preprocessed spectrum (1762 channels). Support-vector "
    "regression with a radial-basis-function kernel [7], a random forest [8], a multilayer "
    "perceptron and the KAN [11] were applied to PLS latent scores; the number of retained scores "
    "was treated as a per-model hyperparameter, and the values selected by the inner "
    "cross-validation for the KAN were 8, 16 and 12 for olive oil, coffee and fruit juice "
    "respectively. The KAN therefore never receives a spectrum directly: it operates on the PLS "
    "latent scores, which is why its symbolic equation is written in the latent variables x₁…x₈ and "
    "must be mapped back to wavenumbers through the PLS loadings (Section 3.8). Compressing the "
    "spectrum to a small set of decorrelated, supervised PLS scores before the KAN both stabilises "
    "training and keeps the resulting equation compact and interpretable. The KAN used a single "
    "hidden layer of width three with cubic B-spline edge functions; inputs were min–max scaled "
    "into the spline grid. A broader width search was evaluated but did not improve cross-validated "
    "accuracy at the present sample sizes, so the compact configuration, which is also the one from "
    "which the equation is read, was retained. The complete pipeline is summarised in Figure 1.")
reg = new_par_after(models_par,
    "Regularisation. The KAN was trained with Adam (learning rate 5 × 10⁻³, batch size 128, 300 "
    "steps; 250 steps for the equation model, with 60 further steps after pruning). A single "
    "regularisation weight λ = 1 × 10⁻³ multiplies a composite penalty on the learned activations "
    "that combines an L1 term (relative weight 1.0) with an entropy term (relative weight 2.0), the "
    "latter encouraging sparse, well-separated edge functions. No penalty was applied directly to "
    "the B-spline coefficients and no weight decay was used. After training, the network was pruned "
    "at node and edge magnitude thresholds of 1 × 10⁻² and 3 × 10⁻² before symbolic conversion. "
    "Capacity is additionally controlled by the PLS compression and by the narrow hidden layer "
    "(width 3); these are complementary to the explicit penalty rather than a substitute for it. "
    "Section 3.6 reports an ablation over λ, the spline grid size, the spline order and the hidden "
    "width, and shows that λ has a narrow usable range.")
step("2.4: front-ends clarified + regularisation paragraph added (R2-C2, R2-C4, R3-C4)")

# Figure 1 — methodology flowchart
f1 = image_after(reg, os.path.join(FIG, "Fig_methodology_flowchart.png"), 5.4)
caption_after(f1, "Figure 1. Analysis pipeline. Preprocessing is selected on training folds only; "
                  "PLS regression and the 1-D CNN consume the full preprocessed spectrum, while "
                  "SVR, the random forest, the MLP and the KAN consume PLS latent scores. The "
                  "dashed panel shows the KAN interpretability chain.")
step("Figure 1 (methodology flowchart) inserted (R2-C2)")

# ==================================================================== 2.5
val_par = find("All performance estimates used grouping by physical sample")
split_p = doc.add_paragraph(style="MDPI_3.1_text")
_style_run(split_p.add_run(
    "The unit of splitting is the physical sample, defined as one prepared blend — one brand at one "
    "adulteration level — of which each matrix contains exactly 55 (5 brands × 11 levels). Every "
    "replicate scan of a blend was assigned to the same partition, so no blend contributed spectra "
    "to both training and test. The protocol is illustrated in Figure 2. We emphasise that the "
    "brand is not the splitting unit: the same brand appears in both partitions at different "
    "adulteration levels, and brand-level extrapolation is assessed separately in Section 3.5."), True)
val_par._p.addprevious(split_p._p)
f2 = image_after(val_par, os.path.join(FIG, "Fig_validation_protocol.png"), 5.6)
caption_after(f2, "Figure 2. Leakage-free splitting protocol. Replicate acquisitions are nested "
                  "within physical blends, and blends — not brands and not individual spectra — are "
                  "the unit that is partitioned. Preprocessing, PLS projection, hyperparameters and "
                  "the detection threshold are fitted inside the training partition only.")
step("2.5: splitting unit stated explicitly + Figure 2 inserted (R1-C4)")

# ==================================================================== 2.6
met_par = find("Quantification was assessed by the coefficient of determination")
new_par_after(met_par,
    "The limit of detection (LOD) and the limit of quantification (LOQ) are reported with "
    "ninety-five-percent confidence intervals obtained by the same cluster bootstrap used elsewhere "
    "in the paper, resampling whole physical samples rather than individual scans (2000 resamples). "
    "The intervals are given alongside every point estimate in Table 3.")
step("2.6: LOD/LOQ expanded and CI procedure stated (R3-C1, R3-C8)")

# ==================================================================== 3.1
set_text(find("The three matrices presented markedly different FTIR fingerprints"),
    "The three matrices presented markedly different FTIR fingerprints (Figure 3). Figure 3 shows "
    "mean raw spectra — averaged over all replicate acquisitions of the authentic samples and of "
    "the most heavily adulterated blends respectively, before any preprocessing — with the number "
    "of contributing spectra given in each legend. These averages are used for display and band "
    "assignment only: all models were trained and evaluated on individual spectra after per-matrix "
    "preprocessing fitted within each training fold, and the KAN, as described in Section 2.4, "
    "operates on PLS latent scores rather than on spectra.")
sp = find("The three matrices presented markedly different FTIR fingerprints")
new_pars_after(sp, [
    "The olive-oil spectra (Figure 3a) were dominated by the triglyceride signature of edible oils: "
    "=C–H stretching of cis-unsaturated fatty acids near 3006 cm⁻¹, asymmetric and symmetric CH₂ "
    "stretching of the acyl chains at 2922 and 2853 cm⁻¹, the ester carbonyl (C=O) stretch at 1743 "
    "cm⁻¹, CH₂ scissoring at 1464 cm⁻¹, and the C–O stretching envelope near 1160 cm⁻¹ [2,16]. "
    "Sunflower oil differs from olive oil chiefly in its higher linoleic acid content, which "
    "perturbs the 3006 cm⁻¹ and 1654 cm⁻¹ regions and the relative intensities within the "
    "fingerprint region. Critically, these are intensity effects on shared bands rather than new "
    "bands: the mean spectra of pure olive oil and of the 30 % sunflower blend are almost "
    "superimposed, which is why this is the most demanding of the three calibrations.",

    "The coffee spectra (Figure 3b) showed a broad O–H envelope near 3300 cm⁻¹, lipid C–H stretches "
    "at 2922 and 2853 cm⁻¹, the lipid ester carbonyl at 1743 cm⁻¹, aromatic C=C and melanoidin "
    "features near 1540 cm⁻¹ associated with Maillard products, and a strong carbohydrate C–O "
    "stretching band at 1020–1080 cm⁻¹. That band is the principal discriminant: malt flour "
    "introduces a pronounced starch C–O feature that pure roasted coffee lacks, and the difference "
    "is clearly visible between the two mean spectra. This is consistent with the near-linear, "
    "high-accuracy calibration obtained for this matrix.",

    "The fruit-juice spectra (Figure 3c) were governed by the O–H stretch near 3300 cm⁻¹ and the "
    "water bending mode near 1640 cm⁻¹, with the carboxylic C=O of citric and malic acid near 1720 "
    "cm⁻¹ and the corresponding COO⁻ feature near 1415 cm⁻¹. The sugar information that "
    "discriminates orange from apple juice is confined to the weak C–O region at 1000–1100 cm⁻¹ and "
    "is superimposed on a dominant, sloping aqueous background. The authentic and 50 %-adulterated "
    "mean spectra are visually almost indistinguishable, which explains both the selection of "
    "first-derivative preprocessing for this matrix and the high limits of detection reported for "
    "it in Section 3.3.",
])
step("3.1: band assignments expanded per matrix (R2-C3, R2-C4)")

print("\nPhase 1 complete.")
doc.save(DST)
print("saved intermediate ->", DST)

# =================================================================== PHASE 2
def para_of(el):
    return Paragraph(el, doc)


def delete(par):
    par._p.getparent().remove(par._p)


def img_pars_before(caption_par, n):
    """The n figure-image paragraphs immediately preceding a caption."""
    out, el = [], caption_par._p.getprevious()
    while el is not None and len(out) < n:
        if el.tag.endswith('}p'):
            out.append(para_of(el))
        el = el.getprevious()
    return list(reversed(out))


def replace_figure(caption_par, n_old, new_png, width_in, new_caption):
    olds = img_pars_before(caption_par, n_old)
    anchor = olds[0]._p.getprevious()
    for o in olds:
        delete(o)
    p = doc.add_paragraph(style="MDPI_5.2_figure")
    p.add_run().add_picture(new_png, width=Inches(width_in))
    anchor.addnext(p._p)
    set_text(caption_par, new_caption)
    return caption_par


# ---- Figure 3 (was Figure 1): 3 images -> one 3-panel figure
cap = find("Figure 1. Mean ATR–FTIR spectra")
replace_figure(cap, 3, os.path.join(FIG, "Fig_1_spectra_panels.png"), 5.6,
    "Figure 3. Mean raw ATR–FTIR spectra of the authentic product versus the most heavily "
    "adulterated blend for (a) olive oil, (b) coffee and (c) fruit juice, with diagnostic "
    "wavenumbers annotated. Spectra are averaged over all replicate acquisitions and are shown "
    "before preprocessing; the number of contributing spectra is given in each legend. Models were "
    "trained on individual preprocessed spectra, not on these averages.")
step("Figure 3 rebuilt as one 3-panel figure with (a)(b)(c) inside (R3-C5, R2-C3, R2-C4)")

# ---- Figure 4 (was Figure 2)
set_text(find("Figure 2. Repeated (5 × 5) group-cross-validated"),
    "Figure 4. Repeated (5 × 5) group-cross-validated R² by model for each food matrix; the "
    "Kolmogorov–Arnold network (KAN) is highlighted.")

# ---- Figure 5 (was Figure 3): keep hold-out parity, add pooled parity as panel (b)
cap3 = find("Figure 3. Independent grouped hold-out parity")
p5b = image_after(img_pars_before(cap3, 1)[0], os.path.join(FIG, "Fig_3b_parity_cvpooled.png"), 4.6)
set_text(cap3,
    "Figure 5. Predicted versus reference authentic olive-oil fraction. (a) Independent grouped "
    "hold-out (17 of the 55 physical samples), comparing PLS and the KAN. The 85 % level is absent "
    "from this particular partition because all five of its blends fell on the training side, and "
    "the 70 % level is represented by a single blend (five replicate scans), which is why the "
    "scatter there is larger and less well determined than elsewhere. (b) The same comparison built "
    "from pooled out-of-fold predictions over the repeated 5 × 5 grouped cross-validation, in which "
    "every one of the 55 blends and all eleven concentration levels appear, each predicted only by "
    "models that never saw it; open markers give the level-wise mean and bars the level-wise "
    "standard deviation. The R² in panel (b) is computed on pooled out-of-fold predictions across "
    "the whole dataset and is therefore not the same quantity as the mean per-fold R² of Table 2.")
step("Figure 5: pooled out-of-fold parity panel added, missing-85 % level explained (R3-C6)")

# ---- Figure 6 (was Figure 4): 3 images -> one 3-panel figure
cap4 = find("Figure 4. Hold-out R² over ten independent grouped splits")
replace_figure(cap4, 3, os.path.join(FIG, "Fig_4_robustness_panels.png"), 6.1,
    "Figure 6. Hold-out R² over ten independent grouped splits for (a) olive oil, (b) coffee and "
    "(c) fruit juice.")
step("Figure 6 rebuilt as one 3-panel figure with (a)(b)(c) inside (R3-C5)")

# =============================================== Table 3: LOD/LOQ + 95 % CI
import pandas as pd
ci = pd.read_csv(os.path.join(FIG, "lod_ci_fixed.csv"))
old_t3 = [c for c in doc.element.body.iterchildren() if c.tag.endswith('}tbl')][3]
t3cap = find("Table 3. Limit of detection and quantification")
set_text(t3cap, "Table 3. Limit of detection and limit of quantification (IUPAC 3σ convention) with "
                "95 % cluster-bootstrap confidence intervals, per food and model.")
rows = [[r.Food, ("SVR" if r.Model == "SVM" else r.Model), f"{r.LOD:.1f}", r.LOD_CI.replace(",", " –").strip("[]"),
         f"{r.LOQ:.1f}", r.LOQ_CI.replace(",", " –").strip("[]")] for r in ci.itertuples()]
newt = table_after(t3cap, ["Food", "Model", "LOD (% adulterant)", "95 % CI",
                           "LOQ (% adulterant)", "95 % CI"], rows, "", red=True)
# remove the placeholder caption the helper made, and the old table
newt._tbl.getprevious().getparent().remove(newt._tbl.getprevious())
old_t3.getparent().remove(old_t3)
step("Table 3 replaced with LOD/LOQ + 95 % confidence intervals (R3-C8)")

# ---- 3.3 detection paragraph: withdraw the 13.7/13.8 claim
det = find("Binary detection was strong but")
set_text(det,
    "Binary detection was strong but, for the grosser adulteration levels, close to saturation: F1 "
    "scores exceeded 0.9 for olive oil and coffee, reflecting that large adulterant fractions are "
    "trivially separable. The more informative quantity is the limit of detection (Table 3). For "
    "olive oil the estimated detection limits were closely similar across all six models "
    "(13.7–14.9 % sunflower oil) and their confidence intervals overlap almost completely, so no "
    "model can be distinguished from another on this criterion; the 0.1 percentage-point difference "
    "between the KAN and PLS carries no statistical weight. For coffee the limits ranged from 8.2 % "
    "(convolutional network) to 14.9 % (support-vector regression), with the KAN at 10.3 %; here "
    "the intervals separate the best models from support-vector regression but not from each other. "
    "For fruit juice the limits were high for every model (30.7–55.5 % apple juice) and the "
    "intervals overlap throughout — the KAN's nominally worst value of 55.5 % has an interval of "
    "22.7–79.7 %, which spans every other model — so the correct statement is that no model "
    "achieves useful trace detection on this matrix rather than that any one model is worse. FTIR "
    "quantification of apple juice in orange juice is therefore a screening-level rather than a "
    "trace-detection capability, and this is a limitation of the matrix rather than of any single "
    "calibration model.")
step("3.3: LOD claim withdrawn, CI-based reading substituted (R3-C7, R3-C8)")

# =================================================================== PHASE 3
import numpy as np

lobo = pd.read_csv(os.path.join(FIG, "lobo_fixed_raw.csv"))
fold = lobo.groupby(["food", "brand", "model"])["R2"].mean().reset_index()
LB = {"oil": "Olive oil", "coffee": "Coffee", "juice": "Fruit juice"}
lobo_rows = []
for f in ["oil", "coffee", "juice"]:
    for m in ["PLS", "MLP", "KAN"]:
        v = fold[(fold.food == f) & (fold.model == m)].R2.values
        lobo_rows.append([LB[f], m, f"{v.mean():.3f} ± {v.std(ddof=1):.3f}",
                          f"{np.median(v):.3f}", f"{v.min():.3f}"])

abl = pd.read_csv(os.path.join(FIG, "ablation_fixed.csv"))
abl_rows = [[r.Food, r.Ablation.replace("lambda", "λ"),
             f"{r.CV_R2_mean:.3f} ± {r.CV_R2_sd:.3f}",
             ("—" if r.Ablation.startswith("Baseline") else f"{r.Delta_vs_baseline:+.3f}")]
            for r in abl.itertuples()]

stab = pd.read_csv(os.path.join(FIG, "stability_summary.csv"))
sdf = pd.read_csv(os.path.join(FIG, "stability_seeds.csv"))
stab_rows = []
for r in stab.itertuples():
    g = sdf[sdf.Food == r.Food].Symbolic_holdout_R2
    stab_rows.append([r.Food,
                      f"{r.Top3_overlap_seeds:.2f} / {r.Top3_overlap_folds:.2f} / {r.Top3_overlap_preproc:.2f}",
                      f"{r.Spearman_seeds:.2f} / {r.Spearman_folds:.2f} / {r.Spearman_preproc:.2f}",
                      f"{g.mean():.3f} ± {g.std(ddof=1):.3f}", f"{g.min():.3f} – {g.max():.3f}"])

anchor = find("Figure 6. Hold-out R² over ten independent grouped splits")

# ---------------------------------------------------- 3.5 leave-one-brand-out
h = new_par_after(anchor, "3.5. Generalisation to unseen brands", "MDPI_2.2_heading2")
last = new_pars_after(h, [
    "The validation protocol of Section 2.5 splits by physical sample, so a model is required to "
    "generalise to blends it has not seen but may have seen other blends of the same brand. Because "
    "commercial variability across brands is a central concern for any deployed authentication "
    "method, we additionally assessed the harder case in which an entire brand is withheld.",

    "For each matrix, models were trained on four brands and tested on the fifth, cycling through "
    "all five brands; preprocessing and the PLS projection were refitted on the four training "
    "brands in every fold. Because the KAN and the multilayer perceptron are stochastic, each fold "
    "was repeated at three random seeds (42, 7, 2024). Table 4 and Figure 7 report the per-brand "
    "results together with the mean and the median across the five held-out brands. We report the "
    "median as well as the mean because, at five folds, a single failed fold dominates the mean.",

    "On olive oil and coffee the KAN transferred as well as PLS and the multilayer perceptron on "
    "four of the five brands (olive oil R² = 0.85, 0.92, 0.85, 0.84; coffee R² = 0.95–0.97), and "
    "collapsed on the fifth in both matrices. That collapse was seed-dependent — for olive-oil "
    "brand 5 the three seeds gave R² = 0.165, 0.325 and −4.01, and for coffee brand 5 they gave "
    "0.83, 0.21 and 0.87 — which identifies it as optimisation instability when the model is "
    "evaluated outside its training domain rather than a systematic failure to transfer. PLS, being "
    "linear and convex, showed no comparable variance (olive oil 0.857 ± 0.031; coffee 0.976 ± "
    "0.006). On fruit juice no model extrapolated across brands: brand 4 produced a negative R² for "
    "every model at every seed (PLS −1.26; multilayer perceptron −0.20 to −0.44; KAN −0.58 to "
    "−0.83), and PLS was the weakest of the three on average, so inter-brand spectral variation in "
    "commercial orange juice evidently exceeds the adulteration signal. Most importantly, "
    "brand-level extrapolation is substantially harder than sample-grouped validation for every "
    "model tested.",

    "We therefore restrict the scope of the paper's claims. The calibrations reported here are "
    "validated across blends within a fixed set of five commercial brands; they are not validated "
    "across brands, and for the aqueous fruit-juice matrix brand transfer fails outright. For the "
    "KAN specifically, the run-to-run variance observed on unseen brands is a practical limitation "
    "that would need to be addressed — most obviously by ensembling over random restarts — before "
    "any deployment could be contemplated. We were not able to validate such an ensemble at the "
    "present sample size, and we prefer to report the limitation rather than a remedy we cannot yet "
    "support.",
])
t4 = table_after(last, ["Food", "Model", "LOBO R² (mean ± SD)", "Median", "Worst brand"], lobo_rows,
    "Table 4. Leave-one-brand-out generalisation: R² on the held-out brand, averaged over three "
    "random seeds per fold.")
f7 = doc.add_paragraph(style="MDPI_5.2_figure")
f7.add_run().add_picture(os.path.join(FIG, "Fig_LOBO.png"), width=Inches(6.3))
t4._tbl.addnext(f7._p)
cap7 = caption_after(f7,
    "Figure 7. Leave-one-brand-out generalisation for (a) olive oil, (b) coffee and (c) fruit "
    "juice. Bars are the mean of three random seeds; dotted lines mark the per-model median across "
    "the five held-out brands.")
step("NEW Section 3.5 + Table 4 + Figure 7: leave-one-brand-out (R1-C5)")

# ------------------------------------------------------------- 3.6 ablations
h = new_par_after(cap7, "3.6. Ablations and a parameter-matched baseline", "MDPI_2.2_heading2")
last = new_pars_after(h, [
    "The benchmark of Section 3.2 establishes that the KAN is competitive, but not which of its "
    "components are responsible, nor whether its behaviour is peculiar to the configuration we "
    "selected. We therefore varied each design choice in turn, holding the rest fixed at the "
    "published configuration (spline grid G = 5, spline order k = 3, hidden width w = 3, "
    "regularisation weight λ = 10⁻³). Each configuration was evaluated by stratified grouped "
    "five-fold cross-validation on the training partition, with preprocessing and the PLS "
    "projection refitted inside every fold and the per-matrix compression held at its tuned value. "
    "Because the number of configurations makes the repeated 5 × 5 protocol prohibitive, this "
    "ablation uses a single grouped five-fold; its baseline values (R² = 0.863, 0.925 and 0.762) "
    "are therefore close to but not identical with those of Table 2 (0.855, 0.927, 0.686), and it "
    "should be read as a comparison within itself — as change relative to its own baseline — rather "
    "than against Table 2. Results are given in Table 5 and Figure 8.",

    "Spline grid size is the most consequential architectural parameter and the only one with a "
    "monotone effect. Increasing G from 5 to 10 costs 0.10–0.20 R² on every matrix, and G = 20 is "
    "catastrophic (olive oil 0.637; fruit juice 0.376; coffee −0.103, i.e. worse than predicting "
    "the mean): at 55 physical samples per matrix a finely resolved spline basis has more degrees "
    "of freedom than the data can constrain. A coarser grid, G = 3, performed marginally better "
    "than the published G = 5 on olive oil (+0.019) and fruit juice (+0.027) and marginally worse "
    "on coffee (−0.012); we report this rather than defend G = 5, since on these data the two are "
    "equivalent within one standard deviation. Spline order had no consistent effect: k = 2 and "
    "k = 4 both slightly improved olive oil and fruit juice and degraded coffee (k = 4: −0.122), so "
    "k = 3 is a reasonable compromise rather than an optimum. Hidden width was close to irrelevant, "
    "changing R² by at most 0.03 on olive oil and coffee across widths of 2, 4 and 5; the one "
    "exception is fruit juice at w = 5 (−0.102, with the standard deviation doubling), consistent "
    "with the extra capacity overfitting the hardest matrix. This confirms that the narrow "
    "bottleneck used for symbolic extraction costs nothing in predictive accuracy.",

    "Sparsification strength proved to be the parameter that most requires reporting. Removing the "
    "penalty entirely (λ = 0) cost 0.01–0.05 R² on all three matrices, so the penalty is doing "
    "useful work. Increasing it tenfold to λ = 10⁻² improved every matrix (olive oil +0.022, coffee "
    "+0.010, fruit juice +0.036), so the published value is not optimal and we say so. Increasing "
    "it a further tenfold to λ = 10⁻¹ destroys the model completely (olive oil −0.045, fruit juice "
    "−0.196, coffee −1.729 with a standard deviation of 3.17). The usable range is therefore "
    "narrow — roughly 10⁻³ to 10⁻², with failure one decade above — and anyone reproducing this "
    "work needs that information.",

    "Preprocessing choice confirmed each per-matrix selection made in Section 2.3, and showed how "
    "consequential the fruit-juice selection is. For olive oil and coffee, SNV and MSC are "
    "statistically indistinguishable (olive oil 0.863 vs 0.864; coffee 0.925 vs 0.929) while the "
    "derivative filters are clearly worse, so either scatter correction would have served. For "
    "fruit juice the choice matters a great deal: SG1 (0.762) and SNV+SG1 (0.768) far outperform "
    "SNV alone (0.581) and MSC (0.510), with the standard deviation tripling for the two "
    "non-derivative options. This is direct evidence for the argument made in Section 2.3 that "
    "derivative preprocessing is required to suppress the sloping aqueous background.",

    "To separate the KAN's architecture from its capacity, we matched a single-hidden-layer "
    "multilayer perceptron to the KAN's actual trainable-parameter count on each matrix and "
    "evaluated it on the identical folds. The published KAN has 580, 1060 and 820 parameters for "
    "olive oil, coffee and fruit juice; the matched perceptrons have hidden widths of 48, 53 and "
    "51, giving 577, 1061 and 817 parameters. Their cross-validated R² was 0.885 ± 0.008 against "
    "the KAN's 0.863 ± 0.036 for olive oil, 0.895 ± 0.083 against 0.925 ± 0.072 for coffee, and "
    "0.765 ± 0.114 against 0.762 ± 0.071 for fruit juice. At equal capacity the two architectures "
    "are therefore equivalent — the perceptron marginally ahead on olive oil, the KAN marginally "
    "ahead on coffee, indistinguishable on fruit juice, with every difference well inside one "
    "standard deviation. We accordingly withdraw parameter efficiency as an argument: the KAN's "
    "smaller parameter count relative to the tuned baselines of Table 2 reflects those baselines "
    "having been tuned for accuracy rather than for size, not an intrinsic efficiency of the "
    "architecture. What the KAN provides that a perceptron of the same size does not is the "
    "closed-form equation, and that is the claim we retain.",

    "Finally, we quantified what symbolic conversion costs by comparing the trained spline network "
    "with its symbolic surrogate on held-out data, averaged over the ten random seeds of Section "
    "3.7. Olive oil: 0.840 ± 0.014 (spline) versus 0.846 ± 0.010 (symbolic). Coffee: 0.971 ± 0.008 "
    "versus 0.972 ± 0.004. Fruit juice: 0.602 ± 0.190 versus 0.666 ± 0.086. Symbolic conversion "
    "cost no accuracy on any matrix; on average it slightly improved held-out R², and on fruit "
    "juice it also more than halved the run-to-run spread. We attribute this to the pruning-and-"
    "symbolic-fitting step acting as a strong structural regulariser — replacing free splines with "
    "a small set of analytic primitives removes precisely the flexibility that was fitting noise. "
    "The effect is within one standard deviation for olive oil and coffee, so we do not claim that "
    "symbolic conversion improves the model; the defensible conclusion is that on these data the "
    "interpretable form is obtained at no cost in accuracy.",
])
t5 = table_after(last, ["Food", "Ablation", "CV R² (mean ± SD)", "Δ vs baseline"], abl_rows,
    "Table 5. KAN ablations: grouped five-fold cross-validated R² on the training partition, each "
    "configuration differing from the published one in a single respect.")
f8 = doc.add_paragraph(style="MDPI_5.2_figure")
f8.add_run().add_picture(os.path.join(FIG, "Fig_ablation.png"), width=Inches(6.3))
t5._tbl.addnext(f8._p)
cap8 = caption_after(f8,
    "Figure 8. KAN ablations for (a) olive oil, (b) coffee and (c) fruit juice. The dashed line "
    "marks the published configuration; bars extending past the left axis are labelled with their "
    "true value. Sparsification at λ = 10⁻¹ destroys the model on all three matrices.")
step("NEW Section 3.6 + Table 5 + Figure 8: ablations and parameter-matched MLP (R1-C7)")

# ------------------------------------------------------------- 3.7 stability
h = new_par_after(cap8, "3.7. Stability of the equation and of the explanation", "MDPI_2.2_heading2")
last = new_pars_after(h, [
    "A symbolic equation is only useful if it is reproducible. We therefore repeated the whole "
    "interpretability pipeline — preprocessing, PLS projection, KAN fit, pruning and symbolic "
    "conversion — under three sources of variation: ten random seeds on the published split, the "
    "five grouped cross-validation folds, and four preprocessing choices (SNV, SG1, SNV+SG1, MSC). "
    "Every R² below is computed on data the model had not seen. Results are given in Table 6 and "
    "Figure 9.",

    "Across ten seeds the symbolic-equation hold-out R² was 0.834–0.864 for olive oil (0.846 ± "
    "0.010), 0.961–0.977 for coffee (0.972 ± 0.004) and 0.468–0.747 for fruit juice (0.666 ± "
    "0.086). The olive-oil and coffee distributions are tight. Fruit juice is far more variable, "
    "and we note explicitly that the value reported for that matrix elsewhere in this paper (0.47, "
    "at the fixed seed used throughout) is the minimum of its distribution rather than a typical "
    "draw; readers should take the range, not the single value, as the description of that "
    "equation's reliability.",

    "Mean pairwise top-3 overlap of the intrinsic importance ranking was 0.77 (seeds), 0.67 (folds) "
    "and 0.61 (preprocessing) for olive oil; 0.71, 0.50 and 0.56 for coffee; and 1.00, 0.63 and "
    "1.00 for fruit juice. The corresponding mean pairwise Spearman rank correlations were 0.89 / "
    "0.68 / 0.58, 0.69 / 0.28 / 0.44 and 0.94 / 0.74 / 0.89. Explanations are therefore reasonably "
    "stable to random initialisation, moderately stable across training folds, and matrix-dependent "
    "across preprocessing — the last being expected, since a different preprocessing yields a "
    "different PLS basis and hence a genuinely different set of latent variables. Coffee is the "
    "least stable case, with a fold-to-fold rank correlation of only 0.28: which latent variables "
    "dominate depends appreciably on which blends are in the training set. Fruit juice is the most "
    "stable, because one latent variable dominates the ranking in every run. That observation "
    "carries a caution worth stating: for fruit juice the explanation is the most reproducible of "
    "the three matrices while the prediction is the least, so ranking stability must not be read as "
    "evidence that a model is trustworthy.",

    "Pruning retained essentially all eight latent variables in every olive-oil and fruit-juice run "
    "(olive oil: 10/10 for seven variables and 9/10 for the eighth; fruit juice: 9/10 for all "
    "eight). For coffee, retention varied considerably (x₁–x₄ and x₇ in 10/10 runs, x₅ in 7/10, x₈ "
    "in 6/10, x₆ in 3/10) and the number of retained variables ranged from five to eight. The "
    "equations are therefore compact in form — short closed expressions over a small latent basis "
    "— but the KAN does not perform reliable variable selection on these data, and we do not claim "
    "that it does. What is reproducible is the predictive equation, not the identity of every term "
    "within it.",
])
t6 = table_after(last, ["Food", "Top-3 overlap (seeds / folds / preproc.)",
                        "Spearman ρ (seeds / folds / preproc.)",
                        "Symbolic hold-out R² (mean ± SD)", "Range over seeds"], stab_rows,
    "Table 6. Stability of the KAN explanation: mean pairwise agreement of the intrinsic importance "
    "ranking across ten random seeds, five grouped cross-validation folds and four preprocessing "
    "choices.")
f9 = doc.add_paragraph(style="MDPI_5.2_figure")
f9.add_run().add_picture(os.path.join(FIG, "Fig_stability.png"), width=Inches(6.3))
t6._tbl.addnext(f9._p)
caption_after(f9,
    "Figure 9. Stability of the KAN explanation. (a) Symbolic-equation hold-out R² across ten "
    "random seeds; horizontal bars mark the mean. (b) Mean pairwise top-3 overlap and (c) mean "
    "pairwise Spearman rank correlation of the intrinsic importance vectors, repeated across seeds, "
    "cross-validation folds and preprocessing choices.")
step("NEW Section 3.7 + Table 6 + Figure 9: explanation stability (R1-C6)")

# =================================================================== PHASE 4
# ---- 3.2: matrix-specific discussion (R1-C8)
bench = find("On the independent grouped hold-out the same ordering held")
new_par_after(bench,
    "These outcomes are matrix-specific and should be read as such. For coffee, the linear PLS "
    "calibration is the best model (R² = 0.968 against 0.927 for the KAN; Holm-corrected p = "
    "0.007). This is the signature of a near-linear spectrum–composition relationship, in which "
    "additional model flexibility has nothing to contribute, and it is the expected result rather "
    "than a shortfall of the KAN; the leave-one-brand-out results of Section 3.5 reinforce it, PLS "
    "being also the most stable model across unseen brands on this matrix (R² = 0.976 ± 0.006). For "
    "fruit juice, the multilayer perceptron is numerically strongest (R² = 0.774 against 0.686), "
    "although the difference does not survive correction for multiple comparisons; the KAN's "
    "contribution on this matrix is a compact interpretable alternative rather than higher "
    "accuracy, and — as Section 3.7 shows — the fruit-juice equation is also the least reliable of "
    "the three, so the interpretability argument is weakest precisely where the chemistry is "
    "hardest. For olive oil, the chemically subtle case, the KAN is statistically indistinguishable "
    "from every baseline except support-vector regression.")
step("3.2: matrix-specific discussion expanded (R1-C8)")

# ---- renumber the trailing sections
for old, new in [("3.5. Interpretability", "3.8. Interpretability: equations, chemistry and agreement with SHAP"),
                 ("3.6. Where the interpretable model", "3.9. Where the interpretable model earns its place"),
                 ("3.7. Comparison with previous studies", "3.10. Comparison with previous studies and limitations")]:
    set_text(find(old), new)
set_text(find("Figure 5. PLS-component loadings"),
    "Figure 10. PLS-component loadings of the olive-oil equation's variables overlaid on the FTIR "
    "spectrum, mapping the equation to vibrational bands.")
set_text(find("Figure 6. KAN intrinsic feature importance"),
    "Figure 11. KAN intrinsic feature importance versus post-hoc SHAP and permutation importance "
    "for olive oil.")
step("sections 3.5–3.7 renumbered to 3.8–3.10; Figures 5–6 renumbered to 10–11")

# ---- 3.10 comparison paragraph (R3-C9)
set_text(find("Our results are consistent with, and in places deliberately more conservative"),
    "Our results are consistent with, and in places deliberately more conservative than, the prior "
    "spectroscopic literature, and we give specific figures rather than qualitative comparisons. "
    "For olive oil, Rohman and Che Man [16] reported R² = 0.999 with a root-mean-square error of "
    "cross-validation of 0.285 % for PLS quantification of palm oil in extra virgin olive oil over "
    "1.0–50.0 % (w/w) using first-derivative spectra; our grouped cross-validated calibration "
    "reaches R² = 0.855 with RMSEP = 3.8 %. Three differences account for the gap, and we state "
    "them rather than leave the comparison implicit: their mixture series was prepared from a "
    "single olive-oil source, so between-brand variability is absent; validation was by ordinary "
    "cross-validation over the mixture series rather than by grouping replicate scans of the same "
    "blend; and palm oil differs from olive oil considerably more in its infrared fingerprint than "
    "sunflower oil does. For roasted coffee, Reis, Franca and Oliveira [19] reported correlation "
    "coefficients near 0.99 for FTIR–ATR/PLS calibrations against multiple adulterants; our "
    "leakage-free coffee calibration gives PLS R² = 0.968 and KAN R² = 0.927. For fruit juice, our "
    "detection limits (30.7–55.5 % apple juice in orange juice) are consistent with the recognised "
    "difficulty of discriminating aqueous sugar–acid systems by vibrational spectroscopy [1,20,21], "
    "and are the reason nuclear magnetic resonance and dual-spectrometer near-infrared approaches "
    "are commonly preferred for this particular authentication problem. That FTIR/NIR chemometric "
    "adulteration analysis is well suited to a food-chemistry readership is established by in-scope "
    "precedents such as the near-infrared versus mid-infrared saffron study of Amirvaresi et al. "
    "[22]. Across these comparisons the distinguishing feature of the present work is not higher "
    "accuracy — it is lower, and deliberately so — but the pairing of honestly validated accuracy "
    "with an intrinsic closed-form equation and a band-level interpretation that the cited "
    "approaches do not provide.")
step("3.10: literature comparison made quantitative (R3-C9)")

# ---- 3.10 limitations (R1-C5, R1-C7, R3-C10)
lim = find("Several limitations should be borne in mind")
set_text(lim,
    "Several limitations should be borne in mind, and the additional experiments reported above "
    "have sharpened rather than softened them. The adulterated samples were laboratory-prepared "
    "binary blends rather than market-collected products, so the calibrations capture controlled "
    "two-component mixing rather than the full variability of commercial fraud. The number of "
    "independent commercial brands per matrix is five; the leave-one-brand-out results of Section "
    "3.5 show directly that this is insufficient for brand-level generalisation, with every model "
    "degrading and none succeeding on fruit juice. The number of physical samples per food is "
    "modest (55 per matrix), which — together with the replicate structure of the spectra — is why "
    "we base our conclusions on repeated, sample-grouped cross-validation and a ten-split "
    "robustness check rather than on any single split.")
new_pars_after(lim, [
    "The reference values used throughout are nominal mixing ratios — volumetric for the liquid "
    "matrices and gravimetric for coffee — and were not verified after preparation by an "
    "independent reference method such as gas chromatography–mass spectrometry, high-performance "
    "liquid chromatography or nuclear magnetic resonance. Any preparation error, incomplete "
    "homogenisation or matrix interaction therefore propagates directly into the calibration "
    "targets, and the reported limits of detection are conditional on the nominal compositions "
    "being accurate. Because the symbolic equations are fitted against those same targets, the "
    "chemical interpretation inherits the same assumption. Independent compositional confirmation "
    "should be regarded as a prerequisite for any quantitative deployment claim.",

    "Detection is screening-level. For the aqueous orange-/apple-juice system the limit of "
    "detection is high for every model and the confidence intervals do not separate them, so this "
    "matrix is best regarded as a qualitative to semi-quantitative screening case rather than a "
    "trace-detection method.",

    "The KAN's advantage is not parameter efficiency. A multilayer perceptron matched to the KAN's "
    "parameter count reaches equivalent accuracy on all three matrices (Section 3.6), so the "
    "architecture's distinguishing property is the closed-form equation it yields, not a better "
    "accuracy-per-parameter trade-off. Its symbolic equations are reproducible in predictive terms "
    "but do not identify a stable sparse variable subset (Section 3.7), and on fruit juice the "
    "equation is appreciably less reliable than on the other two matrices.",

    "Finally, the spectra originate from a single instrument and laboratory. External validation on "
    "independently acquired spectra, on additional instruments, and on genuinely market-sourced "
    "adulteration remains a necessary next step before routine deployment.",
])
step("3.10: limitations rewritten (R1-C5, R1-C7, R3-C10)")

# ---- Conclusions
set_text(find("An intrinsically interpretable Kolmogorov–Arnold network was evaluated"),
    "An intrinsically interpretable Kolmogorov–Arnold network was evaluated for FTIR-based "
    "detection and quantification of adulteration in olive oil, coffee and fruit juice under "
    "strictly leakage-free, sample-grouped validation. The compact KAN was consistently competitive "
    "— statistically indistinguishable from the strongest baselines on olive oil and fruit juice, "
    "and close to the best linear model on near-linear coffee — while providing closed-form "
    "equations whose variables correspond to recognised vibrational bands and whose importance "
    "rankings agree with post-hoc SHAP attribution. Converting the trained network into its "
    "symbolic form cost no accuracy on any matrix.")
concl = find("An intrinsically interpretable Kolmogorov–Arnold network was evaluated")
new_pars_after(concl, [
    "The boundaries of the result are equally clear and we state them together. Linear PLS remains "
    "the better model where the chemistry is linear. The multilayer perceptron was numerically "
    "strongest on fruit juice, where the symbolic equation is also the least reliable. A "
    "parameter-matched multilayer perceptron matches the KAN's accuracy, so parsimony alone is not "
    "the contribution. The extracted equations are reproducible as predictors but do not select a "
    "stable variable subset. And under leave-one-brand-out validation every model degraded, the KAN "
    "additionally showing run-to-run instability on unseen brands and no model succeeding on fruit "
    "juice.",

    "Within these bounds, the KAN offers a combination of competitive accuracy and genuine, "
    "intrinsic transparency that is well suited to exploratory and method-development work in "
    "food-authenticity analysis, and that no other model in this comparison provides. It is not, on "
    "this evidence, ready for routine deployment. Future work should target the three gaps this "
    "study exposes: many more independent brands and instruments, market-collected rather than "
    "laboratory-prepared adulteration, and stabilisation of KAN training under distribution shift — "
    "most plausibly by ensembling over random restarts, which our results suggest would remove the "
    "failure mode we observed but which we could not validate at the present sample size.",
])
step("Conclusions rewritten (R1-C1, R1-C5, R1-C7, R1-C8)")

# ---- Data Availability
da = find("Data Availability Statement:")
set_text(da, da.text.rstrip() + " The revision adds the leave-one-brand-out, ablation, "
    "parameter-matched-baseline and explanation-stability analyses, together with the scripts that "
    "produce them and all revised figures, to the same repository and Zenodo record.", red=False)
for r in da.runs[-1:]:
    r.font.color.rgb = RED
step("Data Availability Statement updated")

# ---- References: fix ref 3 year (DOI unchanged) and add 23-26
r3 = find("3. Nunes, C.A.")
set_text(r3, r3.text.replace("2013,", "2014,").replace("2013, 60", "2014, 60")
         if "2013," in r3.text else r3.text)
if "2014" not in find("3. Nunes, C.A.").text:
    t = find("3. Nunes, C.A.").text
    set_text(find("3. Nunes, C.A."), re.sub(r"\b2013\b(?!\.08)", "2014", t, count=1))
step("Reference 3 corrected to 2014 (DOI unchanged) (R2-C5)")

last_ref = find("22. Amirvaresi, A.")
new_pars_after(last_ref, [
    "23. Zhang, J.; Dou, Y.; Zhang, P.; Shu, X.; Lei, M. Radial basis function Kolmogorov–Arnold "
    "network for coal calorific value prediction using portable near-infrared spectroscopy. "
    "Processes 2025, 13, 3623. https://doi.org/10.3390/pr13113623",

    "24. Li, Z.; Wu, Y.; Lin, D.; Wang, T.; Yan, X.; Feng, S. Application of the frequency-domain "
    "Kolmogorov–Arnold networks model in cancer screening and classification using serum "
    "surface-enhanced Raman scattering. Anal. Lett. 2025, 59, 1476–1495. "
    "https://doi.org/10.1080/00032719.2025.2555931",

    "25. Chang, C.; Wei, Z.; Chen, C.; Liu, S.; Gu, J.; Chen, C. A multi-scale residual network "
    "based on Kolmogorov–Arnold networks combined with Raman spectroscopy for rapid diagnosis of "
    "membranous glomerulonephritis. J. Raman Spectrosc. 2026, 57, 601–613. "
    "https://doi.org/10.1002/jrs.70085",

    "26. Sun, Y.; Peng, X.; Du, F.; He, L.; Lu, Y.; Yuan, Y.; Qu, J. Boosting living Bacillus spore "
    "identification: Kolmogorov–Arnold network-guided convolutional neural network combined with "
    "laser tweezers Raman spectroscopy. Analyst 2026, 151, 187–197. "
    "https://doi.org/10.1039/D5AN00834D",
], style="MDPI_8.1_references")
step("References 23–26 added (R3-C2)")

# ---- global figure cross-reference renumbering in body text
FIGMAP = {"Fig. 1": "Figure 3", "Fig. 2": "Figure 4", "Fig. 3": "Figure 5a",
          "Fig. 4": "Figure 6", "Fig. 5": "Figure 10", "Fig. 6": "Figure 11"}
pat = re.compile("|".join(re.escape(k) for k in FIGMAP))
n = 0
for p in paras():
    if p.style.name != "MDPI_3.1_text":
        continue
    for run in p.runs:
        if pat.search(run.text):
            run.text = pat.sub(lambda m: FIGMAP[m.group(0)], run.text)
            n += 1
step(f"figure cross-references renumbered in {n} run(s)")

doc.save(DST)
print("\n=== DONE ===")
print("edits applied:", len(log))
print("saved ->", DST)


# ------------------------------------------------------- post-process fixes
# The submitted file carries <w:bidi/> in its sectPr (a right-to-left section flag, almost certainly
# a keyboard-layout artefact from authoring). It makes tables render right-to-left in LibreOffice
# and some Word configurations. The paper is English left-to-right, so remove it.
import zipfile, shutil
tmp = DST + ".tmp"
shutil.move(DST, tmp)
zin = zipfile.ZipFile(tmp)
zout = zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED)
for item in zin.infolist():
    data = zin.read(item.filename)
    if item.filename == "word/document.xml":
        x = data.decode("utf-8")
        before = x.count("<w:bidi/>")
        x = x.replace("<w:bidi/>", "")
        data = x.encode("utf-8")
        print(f"  removed {before} <w:bidi/> flag(s) — section set left-to-right")
    zout.writestr(item, data)
zout.close(); zin.close()
os.remove(tmp)
print("post-processed ->", DST)
