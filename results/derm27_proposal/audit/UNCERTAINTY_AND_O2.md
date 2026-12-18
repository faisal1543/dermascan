# DERM-27: verification of the uncertainty estimates and the O2 malignant-referral definition

Validation data only (ResNet-18, T = 1.4213; 1,503 images, 1,122 lesions; 166 melanoma images in 92 lesions; 293
malignant images in 176 lesions). The sealed test split was not read. No rule, threshold, temperature, weight or
application behaviour was changed. Every number below is reproduced by `python -m reasoning.derm27_audit` and is in
`audit_summary.json` (keys named in brackets).

**Bottom line.** The Nadeau–Bengio intervals cannot be justified for this design: their central assumption is
measurably false here. The lesion bootstrap of the whole procedure is computed correctly, but it measures how stable a
procedure that re-tunes itself is, not how uncertain the fixed rule B is. Neither should be the primary estimate. The
primary estimate should be the fixed rule B on the full validation set with a lesion-cluster bootstrap interval,
**89.2% [83.0, 94.5]**, read together with a nested-CV optimism correction that lowers the point estimate to
**about 87%**. That interval is wider than the procedure bootstrap. It was chosen because it answers the question
being asked, not because of its width.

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

### 1c. Added for this check: fixed-rule lesion-cluster bootstrap [`fixed_rule_sampling_uncertainty_full_validation`]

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

**The fixed rule B with a lesion-cluster bootstrap: 89.2% [83.0, 94.5], with the point estimate reduced to about 87%
for selection optimism.**

- **Right rule.** It describes the rule that would actually run.
- **Right unit.** It resamples lesions, the independent unit, and its effective sample size is about 113 melanoma
  images.
- **No unsupported correlation model.** It relies on none.
- **Its weakness.** The 89.2% is optimistic, because B was chosen after looking at this same data. Nested
  cross-validation measures that optimism [`selection_optimism`]: the held-out rate falls short of the training-half
  rate at the chosen shift by
  - **1.8 points** under decoupled + fallback (89.8 → 88.1), and
  - 4.3 points under strict (90.5 → 86.2), which is conditional on the 71 feasible halves and probably overstated.
- **Realistic validation expectation for B.** About **87%**. The plausible range of point estimates is 85–88%. An
  approximate 95% range for the true rate is **about 82–93%**.
  - This range is informal: it is the cluster-bootstrap width placed around the corrected point estimate.
  - It leaves out uncertainty in the correction itself, and the earlier choice of model, temperature and threshold on
    the same validation set. It should be read as a lower bound on the true uncertainty.
- **What it means for the sealed test.** The observed test rate will carry its own sampling error, which is assumed
  to be of similar size. A 15% lesion-grouped split should hold a similar number of melanomas. I have not checked
  this, and the test split was not read.
  - If the true rate is 87%, a normal approximation with the validation design effect puts the chance of an observed
    test rate below 85% at **about 1 in 5**.
  - It is about 1 in 10 if the true rate is 89%, and about 2 in 5 if it is 86%.
- **The other two estimates as sensitivity analyses.**
  - Nadeau–Bengio is a conservative spread for a half-sized sample.
  - The procedure bootstrap shows how stable a self-re-tuning version of the rule would be.

**Correction to AUDIT.md.** Its summary that the uncertainty "spans roughly 83–91% (lesion bootstrap, decoupled)" was
too narrow for the deployed fixed rule. It should read: about 87% expected, with an approximate 95% range of 82–93%.

## 6. O2 malignant-referral definition

Malignant referral (urgent or routine) is the same for every melanoma shift from 0 to −0.15, so A and B do not affect
it.

| Definition | Count | Rate | 95% CI | Against 95% |
|---|---|---|---|---|
| Image level (what DERM-15 implements) | 281/293 images | **95.9%** | Wilson 93.0–97.6; lesion-cluster bootstrap 93.4–98.2 | Point estimate above 95%; interval includes values below |
| Lesion level, any image referred | 174/176 lesions | **98.9%** | Wilson 96.0–99.7 | Above 95%, including the whole interval |
| Lesion level, all images referred | 165/176 lesions | **93.8%** | Wilson 89.2–96.5 | **Below 95%** |
| *(for information)* Lesion-weighted share, i.e. a referral chance for one random photo per lesion | mean over 176 lesions | 96.5% | not computed | — |

93 of the 176 malignant lesions have more than one image. HAM10000 holds 1 to 6 photos of some lesions.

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
