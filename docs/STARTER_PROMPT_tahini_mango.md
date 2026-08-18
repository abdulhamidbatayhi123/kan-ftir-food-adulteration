# Starter prompt — tahini/mango manuscript

Copy everything below the line into a fresh agent session to begin work on the tahini/mango/oils
paper ("Interpretability without sacrificing accuracy: Kolmogorov–Arnold networks with closed-form
calibration equations for food adulteration and quality analysis by vibrational spectroscopy").

---

I'm preparing a manuscript for submission (or revision, if reviewer comments have come back — ask me
which). It covers tahini FTIR adulteration, mango NIR dry-matter content, and a small supporting
edible-oils dataset, benchmarking a Kolmogorov–Arnold network (KAN) against PLS, SVR, random forest,
an MLP and a 1-D CNN. The manuscript is `Manuscript 1 (1).docx`; I'll attach it or point you to it.

The codebase is the `kanfood` repository (this project — check `C:\kan` first). It shares its
pipeline conventions with a companion paper on the same repo, olive oil/coffee/fruit juice, submitted
to MDPI *Foods* as foods-4481855, which has already been through a full peer-review cycle.

**Before doing anything else, read these two files in the repository and follow them:**

1. `docs/LESSONS_FROM_FOODS_REVISION.md` — what three reviewers actually attacked on the companion
   paper, the specific gaps that pattern exposes in *this* manuscript, and a pre-submission checklist
   built from real findings (not generic advice). Section 3 in particular — the parameter-efficiency
   claim — applies to a claim this manuscript is already making in its abstract and highlights.
2. `PLAYBOOK_manuscript_revision.md` (repo root, if present) — the reusable process rules: how to
   verify a number before it goes in a document, how to run the duplicate/contradiction sweep, the
   disclose-and-verify protocol for any data correction, figure-quality checks.

Do not skip these and re-derive the same lessons from scratch — they exist because deriving them the
first time (on the companion paper) took a full review cycle plus a difficult revision.

**What I want from you:**

If this is a **pre-submission pass** (no reviewer comments yet): work through the checklist in
`LESSONS_FROM_FOODS_REVISION.md` §7 against the current manuscript. Specifically:
- Run a parameter-matched MLP baseline against the KAN on both tahini and mango, using the actual
  trainable-parameter count (not an estimate), under the same leakage-free protocol already used for
  the headline results. Report whether the "far fewer parameters" claim in the abstract/highlights
  survives it, and rewrite those claim sites if it doesn't.
- Run a symbolic-equation stability check across multiple random seeds (and ideally folds) for both
  the tahini and mango equations, on held-out data, not training data. Report the R² as a distribution,
  not a single number, if the spread turns out to be non-trivial.
- Add an ablation over the KAN's architecture (grid size, spline order, hidden width, regularisation
  strength) if one doesn't already exist, using the same protocol as the headline benchmark.
- Check whether tahini's validation should be strengthened beyond the single grouped hold-out — a
  leave-one-sample-out or similar — given this is the most likely major reviewer comment based on the
  companion paper's experience.
- Check both raw datasets' sample-coding schemes for any single entry that breaks the pattern the
  rest follow (this exact issue existed in the companion paper's data and had to be disclosed).

If this is a **post-review revision** (I have reviewer comments): give me your reading of how hard
each comment is before writing anything, the way the companion paper's revision was scoped. Distinguish
"needs new computation" from "needs a rewrite" from "needs a figure fix." Flag anything that would
require deleting or moderating a claim already in the abstract or highlights — those need my sign-off,
not a silent rewrite.

**Rigor rules, non-negotiable, both modes:**
- Every new experiment must use the actual data-loading and preprocessing pipeline already in the
  repository, not a reimplementation — check for a `paper1`/`paper2`-style loaders module before
  writing a new one.
- Every number that goes into the manuscript or a response letter must be traceable to a CSV or log
  file produced by a script I can find in the repo. No number typed from memory or estimated.
- If a new analysis produces a number that contradicts something already in the manuscript's tables,
  treat that as a bug in the new analysis until proven otherwise — verify the pipeline matches before
  concluding the manuscript's original number was wrong.
- After any revision pass that adds text near existing text, run a duplicate-sentence sweep across
  the whole document (pairwise similarity, not just a read-through) before calling it done.
- Never fabricate a citation, a DOI, or an experimental detail (sample provenance, instrument
  settings) that isn't recorded somewhere. If something is missing, tell me it's missing and who
  would know the answer — don't guess and don't leave it silently absent either.
- Check the target journal's abstract/word-count limits before finishing an abstract edit, not after.
- When you finish, tell me plainly: is everything done, or is there something only I (or my
  co-authors) can supply — and if so, exactly what, and why you can't infer it yourself.
