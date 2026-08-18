# Playbook: preparing a KAN-food-spectroscopy manuscript for submission / revision

Written after the foods-4481855 (olive oil / coffee / fruit juice) peer-review revision. Every item
below is a lesson from something that actually went wrong in that process, not a generic checklist.
Use this before submitting, and again before any revision, on this paper and on the sibling paper
(tahini + mango, "Interpretability without sacrificing accuracy...").

Read this whole file before touching the manuscript. Work in the order given — later sections assume
earlier ones are done.

---

## 0. The one rule everything else follows

**Never write a number, a citation, or a claim about the data that you have not personally traced to
its source file.** Every defect found in the foods-4481855 revision — the broken experiments, the
contradictions, the fabricated-sounding sample details — trace back to skipping this rule once. If a
number can't be traced, don't print it; say what's missing instead.

---

## 1. Before running any "new" analysis for a revision

**Use the paper's own pipeline. Do not reimplement.**

The single most expensive mistake in the foods-4481855 revision: four new scripts (leave-one-brand-
out, LOD confidence intervals, parameter-matched MLP, symbolic stability) were written against a
freshly reimplemented data loader instead of the one that produced the submitted paper
(`paper2/loaders.py`). Consequences: a brand extractor bug that silently produced R²=0.000 for every
fold, an LOD formula missing the calibration slope, an MLP trained with leaked PLS/preprocessing
fitting, and a stability check scored on training rows. All four were reported as real findings before
anyone checked them against the paper's own numbers.

Before writing a new script:
- [ ] Find the loader/pipeline file that generated the submitted results (grep the repo for the
      exact functions cited in the results tables — `load_oil`, `load_coffee`, `load_juice`, or their
      equivalents in the sibling paper).
- [ ] Import it. Do not copy it, do not "clean it up," do not write a parallel version.
- [ ] Use the same preprocessing selection, the same tuned hyperparameters (check the `_meta.json` or
      equivalent — don't re-guess `n_components`), and the same train/test split logic.
- [ ] After the new script produces a baseline number, check it against the number in the submitted
      paper's own table. If it doesn't match, the pipeline is wrong — stop and fix the pipeline before
      trusting anything else the script produces.

## 2. Verifying every new result before it goes in a document

For each new number:
- [ ] Does it reproduce a published number when run under the published protocol? (See §1.)
- [ ] Is the same estimator used as the original — same formula, same bootstrap scheme, same
      grouping unit for resampling? (The LOD bug: point estimate used slope-corrected IUPAC 3σ; the
      "confidence interval" script dropped the slope entirely and bootstrapped with overlapping
      train/test folds.)
- [ ] Does the *reported* uncertainty (SD, CI) actually contain the point estimate? If a CI doesn't
      bracket the number everyone already believes, that is a hard stop, not a footnote.
- [ ] For anything involving neural-network training (KAN, MLP): run it at 2–3 seeds minimum before
      writing a single-run number into a manuscript. Single-seed brand-transfer numbers in this
      revision ranged from R²=0.17 to R²=−4.0 across seeds — a single run would have reported
      whichever one happened to land.

## 3. Writing the response letter and the new manuscript text

- [ ] State every new finding honestly, including ones unfavorable to the paper's own model. (In this
      revision: brand transfer degrades every model; a parameter-matched MLP matches the KAN, so
      "fewest parameters" was withdrawn as a claim; the LOD "KAN is best" claim was withdrawn once CIs
      showed it wasn't statistically distinguishable.) Reviewers respond far better to "here's the
      honest boundary" than to a defended overstatement.
- [ ] When two things are surprisingly *good* (not just bad), report those too — omitting favorable
      surprises reads as cherry-picking discovered later. (Here: symbolic conversion cost zero
      accuracy on every matrix; the "weak" fruit-juice symbolic R²=0.47 turned out to be the *worst*
      seed in a ten-seed distribution averaging 0.67 — both went into the paper.)
- [ ] After inserting new paragraphs beside retained old ones, **run a sentence-level duplicate sweep
      across the whole document** (see §6 for the method). Four duplications survived a first pass in
      this revision purely because new and old paragraphs made the same point independently.
- [ ] After inserting new sections, **re-read every paragraph that survived from the original** for
      claims the new sections now contradict. Two survived-and-contradicted claims were found only on
      a dedicated pass: "fewest parameters of any learner" (contradicted by the new parameter-matched
      MLP result) and "the larger drop [in symbolic R²] indicates a harder-to-compress relationship"
      (contradicted by the new stability analysis showing zero average cost).
- [ ] Check the abstract word count against the target journal's stated limit (MDPI: ~200 words).
      Rewriting for new findings tends to inflate it — this one grew from 255 to 308 words before
      being cut back to 229.

## 4. Data provenance and lab-only facts

- [ ] Grep the entire repository for any bench-level fact a reviewer might ask about (retail source,
      instrument tolerance, homogenization method, storage temperature, crystal material). If it is
      not recorded anywhere in code or docs, **do not write a plausible-sounding value.** Mark it as a
      placeholder for the author who was at the bench, in the language they'll actually read
      (native-language question sheet with fields to fill, not English prose to translate).
- [ ] If the data pipeline contains any manual correction to a recorded value (typo fix, mislabeled
      sample, outlier reassignment), that correction **must be disclosed in the manuscript**, not just
      documented in a code comment — especially if the raw file is also being released publicly.
      Publishing a raw file that visibly disagrees with an undisclosed silent correction is a bigger
      risk than the original data quirk. Disclose: what the discrepancy was, why you judged it an
      error, what you used instead, and (if computationally cheap) a sensitivity check showing the
      choice doesn't change the conclusion.
- [ ] Never edit a raw data file to match a corrected/analysis value. The correction belongs in code
      (explicit, documented) and in the manuscript (disclosed) — the raw file stays exactly as
      recorded, always. Silently "fixing" a released raw file after the fact converts a defensible,
      inspectable correction into an unexplained and irreversible change to the primary record.

## 5. Figures

- [ ] Every figure must carry MDPI-appropriate captions and panel labels **inside** the image frame,
      not just in the caption text.
- [ ] No internal-only labels, project codenames, or informal titles baked into a figure — check every
      figure image directly (extract from the docx, don't trust the caption to represent the image).
      One figure in this revision had "Paper #2" — an internal working label — printed as its title.
- [ ] Programmatically check that text labels fit inside their boxes in any diagram built with
      matplotlib/graphviz-style shapes — don't eyeball it. (Method: render, get each text's bounding
      box via `get_window_extent()`, compare to its containing box; flag anything within ~2% of
      overflow.) Two boxes overflowed in this revision and were only caught this way.
- [ ] Any figure occupying a full page by itself is a signal to check whether it can be merged into a
      multi-panel figure — an isolated large figure often leaves the rest of the page blank.
- [ ] Diagrams must match the methods text exactly on: which models take the full spectrum vs. which
      take compressed/latent features, and what the actual splitting unit is (physical sample vs.
      brand vs. individual scan). Both were drawn wrong in early diagram drafts here.

## 6. Final consistency sweep (run this once, at the very end, after all edits)

Minimal reusable check (adapt paths):

```python
import docx, re, itertools
from difflib import SequenceMatcher

d = docx.Document("manuscript.docx")
body_style = "MDPI_3.1_text"  # or whatever the journal template's body-text style is named

# 1. duplicate sentences across the whole document
paras = [p for p in d.paragraphs if p.style.name == body_style and len(p.text.strip()) > 100]
sents = [(i, s.strip()) for i, p in enumerate(paras)
         for s in re.split(r"(?<=[.;])\s+", p.text) if len(s.strip()) > 50]
dups = [(a, b) for (i, a), (j, b) in itertools.combinations(sents, 2)
        if i != j and SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.65]

# 2. leftover placeholders / internal labels / stray old-numbering references
full_text = "\n".join(p.text for p in d.paragraphs)
for bad in ["[CONFIRM", "[REVISION", "Paper #2", "TODO", "XXX"]:
    assert full_text.count(bad) <= 1  # exactly the ones you left on purpose, and no more

# 3. figure/table/section numbering is self-consistent
figs = sorted(set(re.findall(r"Figure (\d+)", full_text)), key=int)
tbls = sorted(set(re.findall(r"Table (\d+)", full_text)), key=int)
assert figs == [str(i) for i in range(1, len(figs) + 1)]
assert tbls == [str(i) for i in range(1, len(tbls) + 1)]

# 4. word/x:bidi right-to-left flags (silently reverses table column order in some renderers —
#    check this even if you didn't touch the file; it can be inherited from the template)
import zipfile
xml = zipfile.ZipFile("manuscript.docx").read("word/document.xml").decode("utf-8")
assert "<w:bidi/>" not in xml
```

Run this after *every* batch of edits, not just once at the end — it's cheap and catches regressions
introduced by later fixes (as happened twice in this revision: a fix to one duplication introduced a
syntax error that silently broke figure regeneration for one script run).

## 7. Before telling the user "everything is ready"

- [ ] Render the full PDF and page through it — don't just check the docx paragraph count. Rendering
      caught a near-empty page that structural checks missed.
- [ ] Re-verify every number quoted in the response letter against the number in the manuscript
      against the number in the CSV — three-way, not two-way. A rounding/SD-convention mismatch
      (population vs. sample standard deviation) between the manuscript and the letter survived one
      full round of "final" checks in this revision.
- [ ] Confirm external claims (DOIs, archive versions, "the integration is live") against an
      independent source, not by asserting they *should* work. Zenodo's own API was unreachable from
      this environment; DataCite's API (a different host, same DOI registry) was not, and gave a
      verifiable answer in under a minute. When a status claim can't be verified, say exactly that —
      don't round "I couldn't check" up to "it's fine."
- [ ] Deliver one clearly-labeled package, not a flat pile of similarly-named files. Two near-duplicate
      manuscripts and two near-duplicate cover notes in one folder is a real failure mode — a
      non-technical recipient (a co-author, a professor) cannot tell which one is current. Use
      numbered folders (`1_UPLOAD_TO_JOURNAL/`, `2_CO-AUTHORS_TO_FILL/`, `3_REFERENCE_ONLY/`) and a
      single "read this first" document that names every other file's purpose in one line.
- [ ] Write that top-level note in the language the recipient will actually act in, not the language
      of the underlying documents.

## 8. Applying this to the tahini/mango paper specifically

That manuscript is currently at first-draft/pre-submission stage, not mid-revision, so §1–§2 (protocol
fidelity for *new* experiments) apply less until reviewer comments exist. What applies now:

- Before submission, run the §6 consistency sweep once — it costs nothing and this codebase's
  authoring workflow (draft in pieces, insert new paragraphs beside old ones) is exactly the pattern
  that produced duplications and contradictions in the sibling paper.
- Check §5 (figures) now, before submission rather than after — cheaper to fix an informal figure
  title before a reviewer sees it than to explain it away in a response letter later.
- Check §4 now: does every provenance detail asserted in the Materials section (supplier, instrument
  settings, storage conditions) actually exist in a data or lab-notes file? If any are being written
  from memory, verify with the person who ran the bench work before submitting, not after a reviewer
  asks.
- If this paper shares any data-cleaning logic with foods-4481855 (e.g., a similar sample-ID pattern
  used for grouping, or any manually corrected composition value), apply the same disclose-and-verify
  treatment from §4 preemptively.
