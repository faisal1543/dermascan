# DERM-27 proposal: fuzzy breakpoints for the provisional served model (ResNet-18)

**Status: record of the proposal of 18 Dec.** Option B, with a fix to floor F3, went live on 20 Dec with pull request #31. The active rules are
`fuzzy-v0.2` in `reasoning/rules/rules_v2.json`. "Current rules" below means the rules of 18 Dec, `fuzzy-v0.1-draft` in `rules_v1.json`, now
retired. Who has agreed is in `docs/decisions/derm27-option-b.md`. Validation only (1,503 images, 166 melanomas, 293 malignant, 1,210 benign); the test split was not read.
Input: ResNet-18 calibrated validation outputs, `results/derm53_calibration/val_predictions_resnet18-baseline-none.csv`
(T = 1.4213). Reproduce: `python -m reasoning.sweep_melanoma_shift --predictions <that file> --out results/derm27_proposal`.

> **Correction, 26 Dec 2026 (from Maged's review of pull request #44).**
> - **Comparison with the threshold.** Every interval in the last column of the table below, and every `ci_low` and `ci_high` in
>   `sweep.json`, kept the matched threshold fixed and is too narrow. **Do not quote them.** For option B the corrected interval is
>   **12.1 points lower to 2.8 points higher** (`docs/decisions/derm27-option-b.md`), so an advantage over the threshold is
>   **not established**. The other rows were not recomputed, and no advantage is claimed for them. The point estimates and counts are
>   unchanged. The active rules are compared in `results/derm30_baselines/` (pull request #38).
> - **Malignant referred.** 95.9% (281/293) counts images. The O2 target is for lesions: 165/176 (93.8%), **not met**.
> - The old figures stay in this file for the record.

> **Metric level and later corrections (18 Dec, final).**
> - Unless a figure is marked "lesion level", every rate in this file (including "melanomas urgent" and "malignant referred") is **image level**: the denominator is images.
> - The project lead chose **lesion level, all images referred** as the primary O2 definition for both criteria
>   (pending formal approval). The lesion-level results and the counting rule are in `audit/UNCERTAINTY_AND_O2.md`
>   (sections 6–7) and `docs/decisions/derm27-option-b.md`.
> - Superseded figures are kept here with correction notes, for traceability.

## Current rules on ResNet-18 (O2 targets: >= 85% melanomas urgent, >= 95% malignant urgent or routine, fewer benign urgent than the baselines at equal melanoma recall)

- Melanomas urgent: 84.3% (140/166), 2 short of the target (142). Malignant referred: 95.9% (281/293), above 95% by images; by lesions it is
  93.8% (165/176), so the O2 target is not met.
- Benign urgent: 16.0% (194/1,210); vs the P(mel) threshold at equal melanoma recall: -1.0 points (95% CI -2.5 to +0.5, superseded: see the correction above), not clear.
- 26 melanomas not urgent: 9 have P(mel) <= 0.13 and look benign to the CNN (no rule can reach them without flagging
  many benign lesions: a perception limit); 17 have P(mel) 0.15-0.45 and are sent routine by the medium rule.
- Benign urgent cases come mostly from the melanoma-high floor (F2, 141 of 194) because ResNet-18's P(mel) runs high.

## Proposed change

Keep every rule and every other term. Move the three melanoma terms together by one shift (low, medium, high), the
only knob, because the problem is where ResNet-18's P(mel) sits. Selection rule (written before choosing): the
smallest move that meets both O2 count targets; the team decides whether a safety margin is required.

| Shift | Melanoma terms (low / medium / high) | Melanomas urgent | At monitor | Malignant referred | Benign urgent | Fuzzy minus threshold, benign urgent at equal melanoma recall [old 95% CI, too narrow, see the correction above] |
|---|---|---|---|---|---|---|
| 0 (current) | (0,0,.10,.25) / (.15,.35,.55) / (.40,.60,1,1) | 84.3% (140) | 11 | 95.9% | 16.0% (194) | -1.0 [-2.5, +0.5] |
| **-0.05 (A: minimal)** | (0,0,.05,.20) / (.10,.30,.50) / (.35,.55,1,1) | **86.1% (143)** | 11 | 95.9% | 18.3% (221) | -2.2 [-4.1, -0.3] |
| **-0.075 (B: with margin)** | (0,0,.025,.175) / (.075,.275,.475) / (.325,.525,1,1) | **89.2% (148)** | 11 | 95.9% | 19.6% (237) | -5.4 [-7.2, -3.5] |
| -0.10 | (0,0,0,.15) / (.05,.25,.45) / (.30,.50,1,1) | 91.0% (151) | 11 | 95.9% | 20.5% (248) | -6.6 [-8.6, -4.7] |

Cross-fit (choose on half the lesions, score the other half; `sweep.json`): held-out melanoma-urgent rates range
from 78% to 89% depending on the half, because each half has only about 83 melanomas. Option A meets the target by
one melanoma on the full set and will very likely fall below 85% on test; option B leaves about 4 points of margin. *[Superseded: the 4 points are measured from the optimistic in-sample 89.2%. The nested validation expectation
for B is about 87% (image level), so the real margin is smaller and uncertain; see `audit/UNCERTAINTY_AND_O2.md`.]*

## Trade-offs

- Both options send more benign lesions urgent than the rules of 18 Dec (+2.3 and +3.6 points). O2 also asks for fewer than a plain
  P(mel) threshold at the same melanoma recall. The point estimates are lower, but an advantage is **not established** (see the correction above).
- Against argmax (83.1% melanomas urgent, 16.1% benign urgent) equal melanoma recall cannot be arranged, because
  argmax has one fixed operating point. Report both numbers side by side; this reading of O2 needs approval.
- The 11 melanomas left at monitor do not move with any shift: they are confident benign predictions.
- Breakpoints are tuned to ResNet-18 with T = 1.4213; if the model or temperature changes, they must be re-tuned.
- Tuned and scored on the same validation set: optimistic. DERM-33 on the test set gives the real O2 result.

Candidate rule files for review: `rules_candidate_mel-0.050.json`, `rules_candidate_mel-0.075.json`.

## Nested split-half evaluation (added 18 Dec, at the project lead's request)

> **Corrected 18 Dec (evening).** The first version of `crossfit_shift.py` chose the most positive qualifying shift,
> not the smallest move it was described as choosing. The table and text below use the corrected rule. The follow-up
> audit, covering infeasible folds, uncertainty for overlapping splits, a paired A-vs-B comparison and the malignant
> referral shortfall, is in [`audit/AUDIT.md`](audit/AUDIT.md); read it before relying on any figure here.

`python -m reasoning.crossfit_shift --predictions <ResNet-18 CSV> --out results/derm27_proposal --repeats 50`.
50 repeats of a 2-fold split of the validation lesions, stratified by diagnosis and grouped by lesion
(`StratifiedGroupKFold`, `random_state` = repeat), giving 100 held-out halves of about 83 melanomas each (65-101).
Every method uses the same 100 splits. Per-fold numbers: `crossfit_folds.csv`; summary: `crossfit_summary.json`.

- **Nested** procedures choose the shift on the training half only and are scored on the held-out half:
  A = smallest move with training-half melanoma-urgent >= 85% and malignant referred >= 95%;
  B = the same with the 89% development target.
- **Fixed** shifts were chosen on the full validation set, so their held-out numbers are not independent of the
  choice; they show the spread a fixed rule has across subsets, and they are optimistic.

| Method (100 held-out halves) | Folds scored | Melanomas urgent: mean (SD), range [empirical 2.5-97.5% of halves, not a CI] | Folds < 85% | Malignant referred: mean, range | Folds < 95% | Benign urgent: mean, range |
|---|---|---|---|---|---|---|
| Nested A (85%) | 77 (23 had no feasible shift) | 84.2% (4.9), 73.1-94.5 [76.3-93.0] | **49 of 77** | 95.4%, 93.1-96.9 | 23 | 17.4%, 14.3-22.5 |
| Nested B (89%) | 71 (29 had no feasible shift) | 86.2% (5.2), 73.1-93.3 [76.0-92.4] | **24 of 71** | 95.4%, 93.1-96.9 | 23 | 19.1%, 14.6-23.7 |
| Fixed -0.05 (A) | 100 | 86.1% (3.8), 77.3-93.8 [78.6-93.1] | 40 | 95.9%, 93.1-98.7 | 23 | 18.3%, 15.7-20.9 |
| Fixed -0.075 (B) | 100 | 89.1% (3.1), 81.7-95.1 [83.7-94.1] | 9 | 95.9%, 93.1-98.7 | 23 | 19.6%, 16.6-22.5 |

### Reading

- **The malignant criterion is the fragile one, and no melanoma shift changes it.** On the full validation set it is
  281/293 = 95.9% (95% Wilson CI 93.0-97.6), two lesions above the 95% line; it falls below 95% in about a quarter
  of held-out halves under every method. The 23-29 "no feasible shift" folds are mostly halves where the malignant
  target fails on the training half. Raising it would need the malignancy terms or rules, which is outside this
  proposal.
- **Shift choice is unstable.** Nested B picked shifts from 0 to -0.125 across folds; -0.075 was the most common
  choice (29 of 100), followed by -0.10 (17).
- **Does B's 89.2% generalise?** The full-validation figure (148/166, Wilson CI 83.5-93.0) is where the shift was
  chosen, so it is optimistic. The out-of-sample estimate for the procedure is lower: nested B averages 86.2% on its
  71 feasible halves, and 24 of them fall below 85% (overlapping halves: a count, not a probability). The fixed -0.075 rule averages 89.1% across halves, but it was
  chosen on these same images. A fair expectation for a test set of similar size is somewhere in the mid-to-high 80s,
  with a real chance of falling below 85%. Held-out halves have half as many melanomas as a full set, so their
  spread overstates sampling noise; the nested estimate also includes the extra noise of choosing on half the data.
- **B is still the better candidate than A:** under every method it keeps a higher melanoma-urgent rate (nested
  86.2% vs 84.2%; fixed 89.1% vs 86.1%) at a cost of about 1.3-2.2 points more benign lesions urgent.

## For the decision record

- **O2 requirement stays at 85%** of melanomas urgent (and 95% of malignant lesions urgent or routine). Nothing here
  changes the requirement.
- **About 89-90% is a provisional validation development target**, used only to choose a shift with margin. It is
  not a guaranteed test result and not a revised requirement.
- **Argmax is reported separately as a fixed operating-point baseline** (83.1% melanomas urgent, 16.1% benign urgent
  on validation). No equal-recall comparison with argmax is claimed.
- **Three kinds of number, never mixed:** validation (tuned and scored on the same 1,503 images: optimistic),
  cross-fitted (nested split-half above: closer to out-of-sample, noisier), and sealed-test (DERM-33, after the
  freeze: the only O2 result).
- **Test-set integrity:** this investigation read only the validation C1 CSV and, from `splits/splits.csv`, the
  columns `image_id`, `lesion_id` and `split` (no diagnosis column) to confirm every row is validation. No test
  images, predictions, labels or metrics were read.
