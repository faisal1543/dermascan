# O5 review follow-up and served-model investigation (18 Dec 2026)

**Status: investigation complete. Decision 18 Dec (project lead): keep the selection rule and temperature scaling;
ResNet-18 is the provisional served model. Reporting changes in Part 2 implemented (branches feature/DERM-29-o5-review
and feature/DERM-29-model-card); Part 3 items remain open.** Validation data only (1,503 images, 1,122 lesions); the sealed test split was not read. Every number
below was computed from the committed validation logits (`results/derm26_selection/eval/*.npz`, PR #19) or the
calibrated validation CSVs (`results/derm53_calibration/`, PR #19).

## Part 1. Served-model investigation

### 1.1 Same-method comparison (validation, O1 operating point: melanoma threshold rule from DERM-26)

| Measure | ResNet-18 baseline, no TTA | ConvNeXt-Small 288, no TTA |
|---|---|---|
| 7-class balanced accuracy [95% CI, lesion bootstrap] | 0.794 [0.759, 0.826] | 0.797 [0.744, 0.843] |
| Difference ConvNeXt − ResNet | +0.003 [−0.051, +0.051] | |
| Melanoma sensitivity (by construction) | 0.801 (133/166) | 0.801 (133/166) |
| Melanoma specificity | 0.864 | 0.891 |
| AUROC of P(mel) [95% CI] | 0.921 [0.896, 0.943] | 0.933 [0.912, 0.952] |
| Top-label ECE (15 bins) | 0.031 | 0.016 |
| **Melanoma one-vs-rest ECE (15 bins)** | **0.098** | **0.020** |
| Mean P(mel) vs melanoma prevalence 0.110 | 0.209 | 0.121 |
| Demo-laptop CPU time per case | 0.21 s | 1.06 s |
| Current rules (untuned): melanomas urgent | 84.3% | 65.1% |
| Pre-registered rule 5 on laptop-feasible candidates | **selected** | not selected |

Subgroup melanoma sensitivity (O1 operating point; Wilson CIs on images; lesion level = a lesion counts as caught
if any of its images is; lesion-level CIs from perception/o5_review.py, lesion bootstrap, seed 42):

| Group | ResNet-18 images | ResNet-18 lesions | ConvNeXt-Small images | ConvNeXt-Small lesions |
|---|---|---|---|---|
| Age 30–59 (81 images, 41 lesions) | 0.790 (64/81) | 0.902 (37/41) | 0.704 (57/81) | 0.805 (33/41) |
| Age 60+ (82 images, 50 lesions) | 0.805 (66/82) | 0.840 (42/50) | 0.890 (73/82) | 0.900 (45/50) |
| Difference 30–59 − 60+ [95% CI] | −1.5 [−17.2, +14.1] | +6.2 [−7.5, +19.6] | −18.7 [−32.7, −4.6] | −9.5 [−23.7, +4.2] |
| Female (60 images, 37 lesions) | 0.767 | 0.892 (33/37) | 0.700 | 0.784 (29/37) |
| Male (106 images, 55 lesions) | 0.821 | 0.855 (47/55) | 0.858 | 0.909 (50/55) |
| Difference female − male [95% CI] | −5.4 [−20.8, +10.6] | +3.7 [−10.7, +17.4] | −15.8 [−33.0, +0.2] | −12.5 [−28.8, +2.0] |
| Under 30 | 3 melanomas: too few to compare | | | |

### 1.2 Why ConvNeXt-Small's P(mel) is better calibrated

- Both models were trained with class-weighted cross-entropy (weights from the training split: nv 0.21, mel 1.29,
  df 12.5, vasc 10.0). Weighting moves predicted probability towards rare classes.
- After temperature scaling, ResNet-18 still puts too much probability on melanoma: mean P(mel) 0.209 against a
  true rate of 0.110, with observed melanoma rates below the predicted P(mel) in every one of the 15 bins (for
  example, images with P(mel) 0.53–0.60 are melanoma 22% of the time). It takes the mass mainly from nevus (mean
  P(nv) 0.557 vs prevalence 0.669).
- ConvNeXt-Small's per-class means stay close to the true rates (P(mel) 0.121, P(nv) 0.624).
- A single temperature changes how confident a model is, not which class it favours, so it cannot remove a
  per-class bias. That is why ResNet-18's top-label ECE is acceptable (0.031) while its melanoma ECE is not good
  (0.098). Why the two networks end up with different amounts of bias under the same loss is not established by
  this data; it is an observation, not an explained cause.

### 1.3 The ConvNeXt-Small 30–59 vs 60+ melanoma-sensitivity difference

What the data show (no causal claim):

1. **A score shift, not weaker discrimination.** AUROC of P(mel) within each band is similar (0.930 vs 0.938),
   but melanomas in 30–59 get lower P(mel) (median 0.44 vs 0.79). One pooled threshold (0.2023) therefore catches
   fewer of them. Benign images in 30–59 also score lower (8.9% above the threshold vs 14.0% in 60+).
2. **Near-threshold misses.** 24 of 81 melanoma images in 30–59 are missed; 16 are called nevus and 11 have P(mel)
   between half the threshold and the threshold. In 60+, none of the 9 misses is called nevus.
3. **Age, sex and site move together.** 30–59 melanomas are 54% female and mostly on the limbs; 60+ melanomas are
   80% male and mostly on the back. The age and sex differences cannot be separated with 91 melanoma lesions.
4. **Not robust to the unit of analysis.** The image-level CI excludes 0, but the lesion-level difference is −9.5
   points with a CI of −23.7 to +4.2. 30–59 melanomas have about 2 images per lesion, so image-level figures
   count some lesions twice.
5. Ensembles show the same direction (top-3 −13.7, all-7 −15.0 points, image level, CIs include 0); calibrated
   ResNet-18 does not.

Reading: a pattern worth monitoring and naming as a limitation, not evidence of demographic bias. It was found
among several dozen subgroup comparisons without multiple-comparison correction.

### 1.4 Can ResNet-18's P(mel) be calibrated better without losing melanoma sensitivity?

All variants use ResNet-18's validation logits. Melanoma sensitivity is 0.801 in every row because the
pre-registered threshold rule is re-applied. Fitted methods are also scored cross-fitted (fit on half the lesions,
scored on the other half, both ways) so that the improvement is not fitted to the scoring images.

| Variant (ResNet-18) | 7-class BA | Mel specificity | Top-label ECE (cross-fitted) | Mel ECE (cross-fitted) | AUROC P(mel) |
|---|---|---|---|---|---|
| A. Temperature only (current, T 1.421) | **0.794** | 0.864 | 0.031 (0.032) | 0.098 (0.098) | 0.921 |
| B. Undo class weighting (training-split weights, not fitted on validation) + temperature | 0.676 | 0.880 | 0.017 (0.014) | 0.040 (0.039) | 0.929 |
| C. Per-class bias fitted on validation | 0.730 | 0.880 | 0.042 (0.045) | 0.023 (0.026) | 0.927 |
| D. Vector scaling (per-class scale and bias) fitted on validation | 0.709 | 0.887 | 0.018 (0.028) | 0.019 (0.017) | 0.927 |
| Reference: ConvNeXt-Small, temperature only | 0.797 | 0.891 | 0.016 | 0.020 | 0.933 |

- **Yes for P(mel):** B, C and D bring melanoma ECE to 0.017–0.040 (cross-fitted) and raise specificity at the same
  sensitivity.
- **But balanced accuracy falls by 6–12 points**, because removing the rare-class boost lowers rare-class recall
  (variant D: df 1.00 → 0.56, vasc 0.95 → 0.81, akiec 0.58 → 0.50; nv 0.82 → 0.87). O1 is judged on balanced
  accuracy, so these variants trade O1 for O5/O2 inputs.
- **Possible hybrid (not tested end to end):** keep temperature-only probabilities for the class shown and for O1,
  and feed a recalibrated P(mel) to the fuzzy layer. That is a contract change (two probability sets in C1) and a
  change to the pre-registered calibration step, so it needs approval and its own validation.
- Any variant other than A changes the DERM-26/DERM-53 method ("temperature scaling", also the proposal's O5
  wording) and needs team approval and a CHANGELOG entry before the test run.

### 1.5 The trade-off the team is choosing

| | ResNet-18 (temperature only) | ConvNeXt-Small (temperature only) |
|---|---|---|
| Pre-registered rule | follows it | recorded deviation needed |
| Balanced accuracy | same (difference +0.003, CI ±0.05) | same |
| P(mel) calibration, which the fuzzy layer reads | poor (0.098) | good (0.020) |
| Melanoma specificity at 80% sensitivity | 0.864 | 0.891 |
| Subgroup melanoma sensitivity | no age/sex pattern | lower in 30–59 and female at image level; not robust at lesion level |
| Fuzzy rules today | close to O2 (84.3% urgent) | far from O2 (65.1%); larger DERM-27 re-tune |
| CPU time | 0.21 s | 1.06 s |

No recommendation is made here beyond restating that rule 5, as written, selects ResNet-18. Because the fuzzy
layer reads P(mel) directly, ResNet-18's poor P(mel) calibration is a real cost: its breakpoints will be tuned to
over-confident melanoma probabilities, and the screen will show inflated melanoma percentages. If ResNet-18 is
chosen, the report should say so; if ConvNeXt-Small is chosen, the deviation must be recorded with the
calibration reason, before the test run.

## Part 2. Proposed changes to the O5 analysis (not yet implemented)

The approved O5 wording stays unchanged and visible: *"Calibration error ≤ 0.10 after temperature scaling;
balanced-accuracy gap ≤ 5 points across sex and age bands, larger gaps explained; model card in the interface."*

| # | Your point | Current state of O5_CHATGPT_REVIEW.json | Proposed change | Approval needed? |
|---|---|---|---|---|
| 1 | Keep the 7-class BA age-band requirement | Kept; groups that fail are null with a reason; no partial BA | No change; add an explicit row "O5 age-band BA gap: not computable on validation; expected not computable on test" | No |
| 2 | Minimum class-count rule | Implemented as ≥ 5 images per class, but it is a proposal, not agreed | Keep 5 and apply it everywhere 7-class BA appears (overall, subgroups, gaps) | **Yes: the number 5** |
| 3 | Melanoma sensitivity TP/total + CI; flag < 5 melanomas | TP/total and Wilson CI present; no < 5 flag; gaps already need ≥ 10 | Add `too_small_for_comparison` when < 5 melanomas; keep ≥ 10 for gap computation | **Yes: the 5 and 10 thresholds** |
| 4 | Separate range CI from signed CI | Both exist but under similar names | Rename to `abs_range_ci_pts` (descriptive only) and `signed_diff_ci_pts` (for direction and evidence); add pairwise signed differences when there are more than two eligible groups | No (reporting); **Yes** if pairwise tests are added as evidence criteria |
| 5 | Multiple comparisons | One limitation line | Count the comparisons made (several dozen), state that no correction was applied, report every signed CI as descriptive, and add lesion-level melanoma sensitivity as a robustness check; rewrite the ConvNeXt observation as "not robust at lesion level" | **Yes: adding lesion-level results** |
| 6 | Top-label ECE and melanoma ECE | Top-label per subgroup; melanoma ECE overall only | Add melanoma one-vs-rest ECE per subgroup; label the two clearly; keep top-label ECE as the O5 measure, melanoma ECE as supporting evidence | **Yes: which ECE is the O5 measure** |
| 7 | Model card | Not started | Draft `docs/model_card.md` with the served checkpoint left as "pending decision"; fill after the meeting | No (content), but blocked on the model decision |
| 8 | Model card in the interface | Not started | `GET /model-card` page and a "Model card" link in the header and under "Model output"; a test that the link resolves | No |
| 9 | Test-set protection | Test split never read; all scripts refuse non-validation rows | No change | — |
| 10 | Approval list | — | Below | — |

## Part 3. Decisions requiring team approval before the test protocol is frozen

1. **Served model:** ResNet-18 (rule 5) or ConvNeXt-Small (recorded deviation), with the reason.
2. **Calibration method:** temperature only (as pre-registered and in O5), or an approved alternative for P(mel)
   (Part 1.4), recorded before the test run.
3. **Minimum counts:** ≥ 5 images per class for 7-class BA; < 5 melanomas flagged too small; ≥ 10 melanomas for a
   melanoma-sensitivity gap; ≥ 100 images for an ECE comparison.
4. **Age-band BA gap:** recorded as "not computable" where the count rule fails, keeping the original requirement;
   no partial or re-banded BA substituted.
5. **Supplementary subgroup measures:** melanoma sensitivity (image and lesion level), malignant-vs-benign balanced
   accuracy, top-label and melanoma ECE, all with CIs, reported as descriptive evidence.
6. **How "gap ≤ 5 points" is judged** (two separate questions):
   - *Is there evidence of a difference?* The signed 95% CI excludes 0.
   - *Is there evidence the gap is within tolerance?* The signed 95% CI lies entirely within −5 to +5 points
     (conservative; the usual two one-sided tests at 5% would use the 90% CI).
   - A CI that includes 0 but extends beyond ±5 is inconclusive. O5's gap requirement is met only when the CI is
     within ±5; a point estimate within 5 points with a wider CI is reported as "not demonstrated".
   - Image-level and lesion-level results are reported separately. No supported difference at either level does
     not establish that no disparity exists, and no single result is called proof of bias.
7. **Which ECE is the O5 measure:** top-label (15 bins), with melanoma one-vs-rest ECE as supporting evidence.
8. **Cannot-assess images on test:** how out-of-scope refusals count in O1, O2 and subgroup metrics.
