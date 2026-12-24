# DERM-27: verification of the uncertainty estimates and the O2 malignant-referral definition

Validation data only (ResNet-18, T = 1.4213; 1,503 images, 1,122 lesions; 166 melanoma images in 92 lesions; 293
malignant images in 176 lesions). No test image, prediction or result was used. No rule, threshold, temperature, weight or
application behaviour was changed. Every number below is reproduced by `python -m reasoning.derm27_audit` and is in
`audit_summary.json` (keys named in brackets).

**Metric level.** In sections 1–5, every melanoma-urgent rate is **image level**: the denominator is the 166 melanoma
images. Lesion-level metrics appear only in sections 6–7, where they are labelled. Section 7 defines the counting rule
the project lead chose on 18 Dec, which makes lesion level primary.

**Revision note (18 Dec, after review).** An earlier version of this file (commit c0e6110) gave a probability that the
sealed-test result would fall below 85%, "about 1 in 5". That statement is **withdrawn**: the validation evidence
cannot support a reliable estimate of it (section 5). Everything else from that version is kept. The superseded
figures in AUDIT.md are kept alongside their correction notes, for traceability.

**Bottom line.** The Nadeau–Bengio intervals cannot be justified for this design: their central assumption is
measurably false here. The lesion bootstrap of the whole procedure is computed correctly, but it measures how stable a
procedure that re-tunes itself is, not how uncertain the fixed rule B is. Neither should be the primary estimate. The
primary estimate should be the fixed rule B on the full validation set, image level, with a lesion-cluster bootstrap
interval: **89.2% [83.0, 94.5]**. That figure is an **optimistic fixed-rule validation estimate**, because B was chosen
on the same validation data. The nested cross-validation estimate puts the **validation expectation for B at about
87%**. That is not a guaranteed or predicted test-set result. The 83.0–94.5 interval is wider than the procedure
bootstrap's. It was chosen because it answers the question being asked, not because of its width.

## 1. How each interval was calculated

### 1a. Nadeau–Bengio corrected resampled t interval [`melanoma_procedures.*.nadeau_bengio_mel_urgent`]

- **Inputs.** Each of the 100 held-out halves contributes one melanoma-urgent rate. These halves come from 50 repeats
  of `StratifiedGroupKFold(n_splits=2)`, stratified by diagnosis and grouped by lesion. Under the strict policy, only
  the J = 71 feasible halves enter. Under decoupled + fallback, all J = 100 enter.
- **Formula.** var = (1/J + n_test/n_train)·s², where s is the SD across halves. We set n_test = n_train = 1,503/2,
  so the ratio is 1. The interval is mean ± t(0.975, J−1)·√var.
- **Unit of resampling.** None. The method does not resample. Its implicit unit is one held-out half. A half has
  65–101 melanoma images (median 83) from 35–57 melanoma lesions.
- **How overlap is handled.** Through one assumed constant: every pair of half-estimates is assumed to correlate at
  about ρ = n_test/n_total = 0.5. With J ≈ 100, var ≈ (0.01 + 1)·s², so the effective number of independent halves is
  about 1. The SE therefore equals the SD of a single half:
  - strict B: s = 5.23, SE = 5.27;
  - decoupled B: s = 5.61, SE = 5.63.
  - For comparison, the naive s/√J would be 0.6.
- **Results.**
  - Strict B: 86.2%, 95% CI 75.7–96.7.
  - Decoupled B: 88.1%, 95% CI 76.9–99.2.

### 1b. Lesion bootstrap of the whole procedure [`lesion_bootstrap_of_whole_procedure`]

- **Unit of resampling.** The lesion. All 1,122 validation lesions of every class are resampled with replacement,
  because the strict policy also uses malignant and benign rates. All images of a lesion come together. All copies of
  a resampled lesion share one group, so no lesion is in both halves of a split.
- **Each replicate.**
  - Run 5 repeats of the same 2-fold grouped split, which gives 10 halves.
  - Choose the shift on each training half, exactly as in the nested evaluation.
  - Score the held-out half.
  - Average the 10 held-out rates. Under the strict policy, only the feasible halves are averaged.
- **Replicates and interval.** 300 replicates. The interval runs from the 2.5th to the 97.5th percentile of the 300
  averages.
- **How overlap is handled.** It is not modelled with a formula. The overlapping halves are averaged inside each
  replicate, so their dependence is part of the statistic being bootstrapped. Only differences between replicates
  count as uncertainty.
- **Effective sample size.**
  - All melanoma information comes from 92 lesions. With a design effect of 1.47 (below), that is about 113
    independent melanoma images.
  - About 63% of lesions are distinct in any one replicate.
  - Each 2.5% tail rests on about 7 replicates.
- **Results.**
  - Strict B: 84.4% [73.8, 90.6], SD 4.7.
  - Decoupled B: 87.5% [83.0, 90.8], SD 2.1.

### 1c. Added for this check: fixed-rule lesion-cluster bootstrap (image-level rate, lesions resampled) [`fixed_rule_sampling_uncertainty_full_validation`]

- **What is resampled.** The rule is held fixed and the 92 melanoma lesions are resampled 4,000 times, each lesion
  keeping all its images. The interval is the percentile interval.
- **Results.**

| Fixed rule | Melanomas urgent | Lesion-cluster 95% CI | SE | Wilson (assumes independent images) | Design effect |
|---|---|---|---|---|---|
| Current (0) | 140/166, 84.3% | 77.1–91.0 | 3.6 | 78.0–89.1 | 1.61 |
| A (−0.05) | 143/166, 86.1% | 79.0–92.6 | 3.5 | 80.1–90.6 | 1.65 |
| B (−0.075) | 148/166, 89.2% | 83.0–94.5 | 2.9 | 83.5–93.0 | 1.47 |

- **Wilson is not suitable here.** Images of the same lesion are correlated (design effect 1.5–1.6), so Wilson
  intervals are too narrow.

## 2. Are the Nadeau–Bengio assumptions appropriate here? No.

1. **Its correlation assumption is false for this design** [`nadeau_bengio_assumption_check`].
   - The method assumes the held-out estimates correlate at about +0.5.
   - The two complementary halves of one repeat actually correlate at **−0.76** (B decoupled), −0.63 (B strict) and
     **−0.98** (fixed rule B).
   - The correlation is negative because the halves partition the same 166 melanomas: if one half catches more, the
     other must catch fewer.
   - Averaging the two halves therefore cancels most of the split-to-split noise. The pooled-partition SD is 1.8
     points, against 5.6 for a single half. Nadeau–Bengio gives no credit for this cancellation.
   - The heuristic was proposed for independent random train/test splits with fixed test fractions. Complementary
     2-fold splits are not that design. Bengio and Grandvalet (2004) also showed that no unbiased variance estimator
     exists for K-fold cross-validation.
2. **It answers a different question.** With ρ = 0.5 it measures the uncertainty of a rule tuned on half the data and
   scored on about 83 melanomas. That is closer to a prediction interval for one half-sized sample than to a
   confidence interval for a rate measured on 166.
3. **A symmetric t interval suits a bounded rate near its ceiling poorly.** The upper limit of 99.2% means nothing.
4. **The strict intervals are conditional on feasibility.**
   - 29 of the 100 halves were dropped.
   - They were not dropped at random: they are the halves whose training side held more of the 12 unreferred
     malignant images.
   - The mean and SD therefore describe a self-selected subset.

**Conclusion.** The Nadeau–Bengio numbers should not be reported as confidence intervals. I first reported them in
the audit without checking assumption 1. That check should have come first.

## 3. Is the procedure bootstrap appropriate? It is computed correctly but answers a different question.

1. **It re-tunes in every replicate.** In a resample where melanomas are harder, the procedure picks a larger shift
   and pulls the held-out rate back toward the 89% target. This compresses its variance: the decoupled SD is 2.1,
   which is *smaller* than the fixed rule's sampling SE of 2.9.
   - The deployed system will not re-tune itself on new data. It will run one fixed rule.
   - The decoupled interval is therefore too narrow for the decision being made, and its upper limit (90.8) is held
     down by the averaging.
2. **The strict version mixes two things: melanoma sampling and malignant feasibility.**
   - The infeasible share ranges from 0 to 80% across replicates. That is where its long lower tail (73.8) comes from.
   - The lower tail describes the strict procedure, not rule B.
3. **Technical limits.**
   - With 300 replicates, each percentile bound carries roughly ±1 point of Monte Carlo error.
   - Bootstrapping a procedure that picks from a discrete grid is non-smooth, so the bootstrap is not guaranteed to be
     consistent.
   - Duplicated lesions make each training half less diverse than real data would be.

## 4. Why the two methods differ so much

| Source of the gap | Effect |
|---|---|
| Nadeau–Bengio's SE is the SD of a *half* (about 83 melanomas); the bootstrap measures a mean over all 166 | about √2 on its own |
| Nadeau–Bengio assumes correlation +0.5; the actual within-repeat correlation is −0.76, so averaging cancels noise that Nadeau–Bengio keeps | most of the remaining gap |
| The bootstrap re-tunes the shift in each replicate, which pulls results toward the target | makes the bootstrap narrower than even the fixed rule's own sampling uncertainty |
| The strict policy conditions on feasible halves | affects both; it skews the bootstrap's lower tail |

## 5. Which estimate should be primary

**The fixed rule B with a lesion-cluster bootstrap: 89.2% [83.0, 94.5] (image level), read with a nested optimism
correction to about 87%.**

- **Right rule.** It describes the rule that would actually run.
- **Right unit.** It resamples lesions, the independent unit, and its effective sample size is about 113 melanoma
  images.
- **No unsupported correlation model.** It relies on none.
- **89.2% is optimistic.** It is a fixed-rule validation estimate, and B was selected using this same validation data.
- **How large the optimism is** [`selection_optimism`]. In nested cross-validation, the held-out rate falls short of
  the training-half rate at the chosen shift by:
  - **1.8 points** under decoupled + fallback (89.8 → 88.1);
  - 4.3 points under strict (90.5 → 86.2). This is conditional on the 71 feasible halves and probably overstated.
- **About 87% is the nested validation expectation for B**, image level. The point estimates range from 85% to 88%
  depending on the policy.
  - It is not a guaranteed test-set result, and it is not a test-set prediction.
- **The approximate 82–93% range is informal and descriptive.** It is the cluster-bootstrap width placed around the
  corrected point estimate.
  - It is **not a formal confidence interval, and not a test-set prediction interval**.
  - It leaves out uncertainty in the optimism correction. It also leaves out the earlier choice of model, temperature
    and threshold on the same validation set.
  - It should be read as a lower bound on the true uncertainty.
- **Whether the sealed test will fall below 85%: not estimable.** The validation evidence cannot support a reliable
  probability.
  - Such a number would need the true rate, which is known here only roughly.
  - It would also need the test set's size and lesion structure, which were not inspected, and a valid model of the
    optimism.
  - The only safe statement is qualitative: an observed test result below 85% is plausible.
- **The other two estimates as sensitivity analyses.**
  - Nadeau–Bengio is a conservative spread for a half-sized sample.
  - The procedure bootstrap shows how stable a self-re-tuning version of the rule would be.

**Correction to AUDIT.md.** Its summary that the uncertainty "spans roughly 83–91% (lesion bootstrap, decoupled)" was
too narrow for the deployed fixed rule. The superseded text is kept there, with a correction note. It should read:
about 87% nested validation expectation, with an informal 82–93% range.

## 6. O2 malignant-referral definition

Malignant referral (urgent or routine) is the same for every melanoma shift from 0 to −0.15, so A and B do not affect
it.

| Definition | Count | Rate | 95% CI | Against 95% |
|---|---|---|---|---|
| Image level (what DERM-15 implements) | 281/293 images | **95.9%** | Wilson 93.0–97.6; lesion-cluster bootstrap 93.4–98.2 | Point estimate above 95%; interval includes values below |
| Lesion level, any image referred | 174/176 lesions | **98.9%** | Wilson 96.0–99.7 | Above 95%, including the whole interval |
| Lesion level, all images referred | 165/176 lesions | **93.8%** | Wilson 89.2–96.5 | **Below 95%** |
| *(for information)* Lesion-weighted share, i.e. a referral chance for one random photo per lesion | mean over 176 lesions | 96.5% | not computed | — |

93 of the 176 malignant lesions have more than one image. In this validation set, malignant lesions have 1 to 3 images:
83 lesions have 1, 69 have 2 and 24 have 3.

**Recommended primary definition: lesion level, all images referred.**

- **What it measures.** The application scores the single photo it receives and does not combine photos of one
  lesion. A malignant lesion counts as safely triaged only if it is referred *whichever* of its photos is submitted.
  "All images referred" measures exactly that, and it matches the safety intent of "malignant lesions referred".
- **Why not "any image referred".** It credits a lesion when any one photo was referred, even though the user might
  have submitted a different one. It describes a multi-photo workflow the application does not have, and it is the
  most favourable of the three.
- **Why not image level.** It weights lesions by how many photos the dataset happens to hold.
- **Its weakness.** It is a worst-case measure. It penalises lesions with more photos simply because they have more
  chances to fail. The lesion-weighted share (96.5%) is arguably the best estimate of the expected referral rate for
  one photo per lesion. I list it for completeness. It is not my recommendation: it was not one of the three
  definitions you asked about, and its passing value should play no part in choosing it.
- **Supplementary reporting.** Image level and "any image referred".
- **Status on validation.** Under the recommended definition, the 95% target is **not met** (93.8%).

**The definition affects the melanoma criterion too.** If O2 is assessed per lesion, the 85% melanoma criterion should
be read the same way [`melanoma_urgent_lesion_level_definitions`]:

| Melanomas urgent | Image level | Lesion, any image | Lesion, all images (Wilson 95%) |
|---|---|---|---|
| Current | 84.3% | 85/92, 92.4% | 75/92, 81.5% (72.4–88.1) |
| A | 86.1% | 86/92, 93.5% | 77/92, 83.7% (74.8–89.9) |
| B | 89.2% | 87/92, 94.6% | 79/92, **85.9%** (77.3–91.6) |

Under "all images", B clears 85% on validation by 1 lesion and A falls short. One definition should apply to both
criteria, and it must be fixed before the test is unsealed.

**Is an amendment or formal approval required?** Yes, approval is required under every choice:

- **Keep image level as primary.** O2's wording says "lesions" while the measurement counts images. Either amend the
  O2 text to say "images", or record an approved deviation.
- **Move to any lesion-level definition.** The 95% figure and the word "lesions" stay as they are. But the
  operational definition of a referred lesion is written down nowhere. It must be added as an approved clarification
  in the requirement or the test protocol (DERM-32).
  - This also changes the evaluation method used in DERM-15 and in the design report. Under your standing
    instruction, that change needs your approval.
  - If O2 is part of the submitted proposal, the course's change-control rules may apply as well. I cannot check
    these without the project brief.

Nothing here claims an O2 pass:

- Image level passes on its point estimate only.
- "Any image" passes but is the most favourable definition.
- The recommended definition fails.

Nothing has been changed in the requirement, the protocol or the code.

## 7. Decision recorded by the project lead (18 Dec 2026), pending formal approval

**Primary O2 definition for both criteria: lesion level, all images referred.** Image level and "any image referred"
are kept as supplementary metrics.

**Counting rule, so the evaluation can be reproduced.**

1. **The unit is the lesion.** A lesion is the HAM10000 `lesion_id`. All images sharing a `lesion_id` belong to one
   lesion. Every lesion in validation has one diagnosis (checked: 0 lesions with mixed `dx`).
2. **Per-image outcome.** Each image is scored on its own by the served pipeline: CNN → temperature scaling → fuzzy
   rules. There is no aggregation across images inside the app.
3. **Melanoma criterion.**
   - **Denominator:** lesions with `dx = mel` (92 in validation).
   - **Numerator:** melanoma lesions where **every** image's urgency is `urgent`.
   - **Target:** ≥ 85%.
4. **Malignant criterion.**
   - **Denominator:** lesions with `dx` in {mel, bcc, akiec} (176 in validation).
   - **Numerator:** malignant lesions where **every** image's urgency is `urgent` or `routine`.
   - **Target:** ≥ 95%.
5. **Interval.** A Wilson 95% interval over lesions, which are the independent units.
6. **Supplementary metrics.**
   - **Image level:** numerator and denominator are images.
   - **Lesion level, any image:** a lesion counts if at least one of its images meets the condition.
7. **Images the system declines to assess (cannot-assess).** Validation used no out-of-distribution gate, so there
   were none. How such images count on the test set is an open item in the DERM-32 protocol. It must be decided under
   the same lesion rule before unsealing.
8. **Code.**
   - Melanoma: `reasoning/derm27_audit.py`, `melanoma_lesion_definitions()`.
   - Malignant: the `malignant_referral` block of `main()`.
   - Outputs: `audit_summary.json` under the keys `melanoma_urgent_lesion_level_definitions` and
     `malignant_referral`.
   - The sealed-test scoring script (DERM-32) must apply the same rule.

**Status on validation under this definition.**

| Criterion | Rule | Result | Wilson 95% | Target |
|---|---|---|---|---|
| Melanoma urgent | current | 75/92 = 81.5% | 72.4–88.1 | 85%: not met |
| Melanoma urgent | B (proposed, not active) | 79/92 = 85.9% | 77.3–91.6 | 85%: met on the point estimate only (by one lesion) |
| Malignant referred | any rule | 165/176 = 93.8% | 89.2–96.5 | 95%: **not met** |

**O2 is not claimed to pass.** The definition change still has to go through the project's formal approval process.
It also has to be recorded in the requirement or test protocol (DERM-32) before the test freeze.
