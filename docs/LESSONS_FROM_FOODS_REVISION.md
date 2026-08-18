# Lessons for the tahini/mango manuscript, from the foods-4481855 review

**Read this before touching `Manuscript 1 (1).docx`** (tahini FTIR + mango NIR + oils, the
Elsevier-style sister paper) **or its repository, `kanfood-tahini-mango`.**

This document distills what a full peer-review revision of the companion paper (foods-4481855 —
olive oil, coffee, fruit juice, submitted to MDPI *Foods*) actually looked like once three reviewers
had gone through it, and what went wrong along the way while fixing it. Same authors, same KAN
methodology, same lab, same codebase family (`kanfood`). Assume this paper will be reviewed by
people with the same instincts. Front-load the fixes instead of waiting for the review to force them.

Do not re-derive this from scratch — read it, then check the current manuscript against each item.

---

## 1. What reviewers actually attacked, on the sister paper

Three reviewers, 23 comments total. None were fatal; all were about **rigor of validation** and
**honesty of framing**, not about the core idea. The pattern, ranked by how often it recurred:

1. **"You haven't shown this generalises."** The paper validates by grouping replicate scans within
   a fixed set of samples/populations, but never tests transfer to something genuinely unseen —
   a brand, an instrument, a season not in the training pool. *This manuscript already does better
   than the sister paper here* (mango uses a real across-season external test), but tahini uses only
   a grouped hold-out within five samples — the same structure that drew R1-C5 on the sister paper.
   **Expect a reviewer to ask for a leave-one-sample-out or cross-instrument check on tahini.**
2. **"Is the symbolic equation stable, or did you get lucky with one seed?"** Report a single R² for
   the closed-form equation and a reviewer will ask whether it holds under a different random seed,
   a different fold, a different preprocessing choice. It usually does, roughly — but "usually" and
   "roughly" need numbers, not assertion.
3. **"Where does the accuracy actually come from — architecture or capacity?"** Any paper claiming
   the KAN is compact *and* accurate will be asked for a parameter-matched baseline. Run it before
   it's asked for. (See §3 below — on the sister paper this became the single most damaging finding,
   because it forced withdrawing a claim the abstract had made.)
4. **"Justify design choices you asserted rather than showed."** Why compress to PLS scores before
   the KAN — what does the ablation show? Why this grid size / spline order / hidden width, and not
   another? "We used a compact configuration" is not itself evidence.
5. **"State exactly what confidence you have in comparisons you've called significant/tied."** Two
   models sitting within each other's confidence interval is not "equal" until stated as such with
   the interval, not just the point estimate.

## 2. The concrete gaps in the sister manuscript, read against these patterns

Read `Manuscript 1 (1).docx` with this checklist. Line up each item against the review pattern above
before submission, not after.

- **Tahini's validation is a single grouped hold-out** (38/17 samples), same shape as the criticism
  the companion paper received (R1-C4/C5). Section 2.4 states the split but never tests transfer
  beyond it. Adding a leave-one-sample-out (analogous to the companion paper's leave-one-brand-out)
  costs an afternoon of compute and pre-empts the single most likely major comment.
- **Adulteration detection saturates at F1 = 1.00 for the top three models** on tahini. That is stated
  as a strength ("gross adulteration levels") but a careful reviewer will ask exactly what R3-C3 asked
  on the companion paper: is the sample diversity (5 tahini sources) sufficient to characterise real
  variability? The same defensible answer applies — state it before being asked.
- **Symbolic-equation stability across seeds is not reported anywhere.** Section 3.1 reports one
  equation, one R² (0.948), at what is presumably a fixed seed. The companion paper's Section 3.7
  (stability across seeds/folds/preprocessing) is the template — and on the companion paper, running
  it revealed the single-seed value was the *minimum* of the distribution, not typical. Check whether
  the tahini/mango equations have the same property before a reviewer finds it.
- **No parameter-matched baseline.** The abstract and conclusions lean on "by far the smallest model"
  (tahini: 684 vs 2947 params) and "fewer... than both the MLP and CNN" (mango: 8996 vs 10881/9041) as
  part of the headline claim. On the companion paper this exact claim did not survive a parameter-
  matched MLP test — the matched model reached equivalent accuracy, and parsimony had to be
  withdrawn as an advantage in three separate places in the text (abstract, a benchmark-discussion
  paragraph, and the "where the model earns its place" section). **Run the matched-MLP test on both
  tahini and mango before submitting.** If it comes out the same way, rewrite those three claim sites
  *before* review rather than in a rushed revision after. If it comes out differently (matched MLP
  does *not* match KAN here), that is a genuinely stronger result than the companion paper got — say
  so explicitly and cite the contrast.
- **No ablation over grid size / spline order / hidden width / sparsification strength.** Section 2.3
  states the architecture choices as settled ("compact architectures... so that the network remained
  small and amenable to symbolic extraction") without showing why. On the companion paper this
  ablation surfaced a real and useful finding — the published sparsification weight was not optimal,
  and the failure mode one decade above it was severe (R² collapsing to negative). Worth knowing
  in advance rather than defending an unexamined default under review.
- **The mango accuracy-interpretability "dial" (Section 3.2) is a good honest framing — keep it.**
  It already does explicitly what the companion paper's Section 3.6 had to be forced into: stating
  that a different, larger configuration trades interpretability for accuracy, rather than picking
  one number and hiding the trade-off. This is the paper doing the review's job for itself. More of
  this, not less.
- **The cross-food transfer result (Section 3.3, r ≈ 0.40) is honestly hedged already** ("we present
  transfer as supporting evidence, not a headline"; oils flagged as underpowered at n=120). Good.
  Don't let a later editing pass upgrade this into a stronger claim than the data supports — that
  exact failure mode (a paragraph surviving edits and drifting out of sync with a hedge stated
  elsewhere) is what produced the internal contradictions on the companion paper (see §4).

## 3. The parameter-efficiency trap, specifically

This is worth its own section because it was the most consequential finding on the companion paper
and this manuscript makes the identical claim in the identical place (abstract, highlights, and
discussion).

The claim pattern is: *"KAN matches the accuracy of larger baselines while using far fewer
parameters, therefore its architecture is more efficient."* That inference does not follow. A smaller
model matching a larger, differently-tuned one shows only that the *task* did not need the larger
model's capacity — not that the KAN architecture is intrinsically parameter-efficient. The correct
test is a same-size comparison: an MLP built to have the *same* parameter count as the KAN, trained
under the same protocol. On the companion paper that test showed the matched MLP reached statistically
equivalent accuracy on all three matrices, which forced three claim sites to be rewritten and the
claim itself replaced with "the KAN's distinguishing property is the equation, not parameter
efficiency."

Run this test on tahini and mango now. Either:
- **It replicates** (matched MLP performs equally) — rewrite the abstract's "by far the smallest
  model" framing to lead with the equation instead, before a reviewer forces the same rewrite later
  under time pressure, or
- **It does not replicate** (matched MLP underperforms) — this is a stronger and more interesting
  result than the companion paper obtained. Report both the raw parameter-count comparison and the
  matched-parameter comparison, and note explicitly that this differs from the companion paper's
  finding. That contrast is itself worth a sentence, since reviewers of KAN papers are increasingly
  aware of this exact critique (a "reviewer 2" of this kind is now a genuine possibility given how
  common the RBF-KAN / hybrid-KAN spectroscopy literature has become — see the four papers cited on
  the companion paper's R3-C2, §5 below).

## 4. Process failures worth avoiding on this manuscript's revision cycle

These cost real time on the companion paper and were entirely avoidable.

- **Inserting a new paragraph next to a retained one, without checking for restatement.** Four places
  ended up saying the same thing twice — once in text that survived from the original submission,
  once in a newly added paragraph answering a specific reviewer comment — because the new text was
  appended beside the old rather than checked against it. Concretely: run a sentence-level similarity
  sweep (pairwise `SequenceMatcher` ratio, threshold ~0.65-0.7, on every paragraph) after any revision
  pass that adds text near existing text. This is cheap and caught real duplication that a manual
  read had missed twice.
- **New quantitative sections silently contradicting old qualitative claims.** Adding a section that
  shows parameter-matched accuracy is equivalent, while an earlier untouched paragraph still calls
  the model "the most parsimonious learner" or lists parameter count as evidence of efficiency, is a
  direct self-contradiction sitting two pages apart. After any revision that changes what a result
  means, grep the whole document for the superseded framing (`parsimon`, `fewest`, `smallest model`,
  `efficient`, etc.) and check every hit against the new finding.
- **Figures inheriting informal titles or internal working labels.** One companion-paper figure
  literally had "Paper #2" — an internal project label — embedded in its title, because it was a
  debugging/working chart promoted straight to publication without restyling. Before finalizing any
  figure: render it and read every string in it, not just the caption. Check for (a) internal labels,
  (b) titles duplicating the caption (MDPI/Elsevier convention puts the description in the caption,
  not the image), (c) legends or boxes with text wider than their container, (d) stale cross-references
  baked into annotation text (e.g., a box that says "see Section 3.4" when renumbering moved that
  content to 3.5).
- **A stray formatting artifact in the original submission going unnoticed for months.** The
  companion paper's submitted `.docx` carried a right-to-left section flag (`<w:bidi/>`), invisible in
  normal editing but causing every table to render with reversed column order in some viewers. If a
  table in the current sister manuscript ever looks like its columns are in a strange order, check the
  section properties XML, not the table itself.
- **An abstract that grows past the journal's length limit during revision.** Adding honest caveats
  to an abstract (the right thing to do) pushed the companion paper's abstract from 255 to 308 words
  against MDPI's ~200-word guidance. Check the target journal's abstract word limit *before* editing,
  not after, and budget the caveats against it from the start.
- **An unresolved data-provenance question left implicit rather than stated.** The companion paper's
  fruit-juice dataset had one sample (out of 55) whose recorded composition value was inconsistent
  with every other sample's coding scheme. The correction was made in code but not disclosed in the
  manuscript, even though the *raw, uncorrected* file was simultaneously published via the Data
  Availability Statement — meaning any reader downloading the data would find a value the paper's
  results didn't match, with no explanation. The fix was a four-sentence disclosure: state the
  inconsistency, state the reasoning for the correction, state that the raw file is released
  unaltered so the choice can be checked, and — critically — **run and report a sensitivity check**
  showing the conclusion doesn't depend on the disputed value. That combination (transparency +
  quantified insensitivity) turns a potential integrity question into a demonstration of rigor.
  **Check the tahini and mango datasets for any analogous single-entry inconsistency before
  submission** — if the sample-ID coding scheme implies a value that the recorded value contradicts
  anywhere, resolve and disclose it now, not after a reviewer or a curious reader finds it first.

## 5. Literature framing reviewers will expect

The companion paper's R3-C2 asked for the KAN-in-spectroscopy literature to be situated explicitly
rather than asserted as absent. This manuscript's introduction already cites two relevant works
(Zhang et al. 2025 RBF-KAN for coal NIR; Nguyen et al. 2025 SMART-NIR) — good, keep doing this. Two
more appeared in 2025-2026 that are relevant to KAN-in-spectroscopy generally (not food-specific, so
they don't threaten the novelty claim, but they strengthen the "this is a live area" framing a
reviewer will want):

- Frequency-domain KAN for cancer screening via serum SERS (*Anal. Lett.* 2025).
- Multi-scale residual KAN with Raman spectroscopy for membranous glomerulonephritis diagnosis
  (*J. Raman Spectrosc.* 2026).

Verify each citation's bibliographic details independently before adding (do not trust this list's
formatting) — the companion paper's revision process caught and fixed a reference-year/DOI mismatch
introduced by a careless edit (the year was corrected but the DOI was accidentally changed to match
the wrong year; DOIs are opaque identifiers and must never be edited to "fix" a date).

## 6. What NOT to copy from the companion paper's process

The companion paper's *first* revision draft (before it was corrected) made several analysis
mistakes worth naming so they aren't repeated here: a leave-one-X-out script that silently held out
individual samples instead of groups because of a regex bug (produced a spurious R²=0 for every
fold); an LOD confidence-interval bootstrap that dropped the calibration slope from the formula and
overlapped train/test in the resample; a parameter-matched-MLP test that trained on the full dataset
before splitting (leakage) and undercounted the KAN's real parameters by more than half; a stability
analysis that scored the symbolic equation on its own training rows instead of held-out data. Every
one of these produced numbers that contradicted the paper's own main tables. **Whenever a new
experiment is run for this manuscript, its output must be checked against the numbers already in the
manuscript before it is written up — a new analysis that silently disagrees with the existing tables
is a bug in the new analysis, not a new finding, until proven otherwise.**

## 7. A short pre-submission checklist, generalized from all of the above

Before this manuscript is submitted or resubmitted, work through this list against the current draft:

- [ ] Does every "smallest/fewest-parameter" claim have a parameter-matched baseline behind it?
- [ ] Is the symbolic equation's R² reported as a distribution (seeds/folds), not a single number,
      or is there a clear reason a single number suffices here?
- [ ] Is there an ablation justifying the architecture (grid, spline order, width, regularisation)?
- [ ] Does validation include something beyond a within-pool grouped hold-out — an unseen sample,
      instrument, season, or population — for every dataset, not just mango?
- [ ] Does every dataset's sample-coding scheme get checked for internal inconsistencies (a single
      entry that breaks the pattern the other N-1 entries follow)?
- [ ] Read every figure's embedded text, not just its caption — any internal titles, working labels,
      or stale cross-references?
- [ ] Run a duplicate-sentence sweep across the manuscript after any revision pass.
- [ ] Grep for claim words (parsimon-, efficient, smallest, fewest, tied, significant) and verify
      every instance still matches the evidence after any new experiment changes what a result means.
- [ ] Check the target journal's abstract/word-count limits against the current draft.
- [ ] Check the submitted `.docx`'s raw XML for stray formatting flags if anything renders oddly
      (table column order, RTL text runs) in any viewer.
- [ ] Verify every literature citation's year/DOI/journal independently; never edit a DOI to match a
      corrected year.
