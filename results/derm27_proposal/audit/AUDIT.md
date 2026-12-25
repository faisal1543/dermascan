# DERM-27 follow-up audit: infeasible folds, uncertainty, A vs B, malignant referral

**Status: audit of a proposal. Nothing is approved or applied.** The active rule file `reasoning/rules/rules_v1.json`
(`fuzzy-v0.1-draft`) and the application's behaviour are unchanged. Validation only (1,503 images, 1,122 lesions);
from `splits/splits.csv` only `image_id`, `lesion_id` and `split` were read; no test images, predictions, labels or
metrics were accessed. Reproduce: `python -m reasoning.derm27_audit --predictions
results/derm53_calibration/val_predictions_resnet18-baseline-none.csv --out results/derm27_proposal/audit` (about 1 minute).

> **Metric level and later corrections (18 Dec, final).**
> - Unless a figure is marked "lesion level", every rate in this file is **image level**: the denominator is images.
> - The project lead chose **lesion level, all images referred** as the primary O2 definition for both criteria
>   (pending formal approval). The lesion-level results and the counting rule are in `UNCERTAINTY_AND_O2.md`
>   (sections 6–7) and `docs/decisions/derm27-option-b.md`.
> - Superseded figures are kept here with correction notes, for traceability.

## 0. Correction to the earlier nested results (commit 41b51e4)

The earlier README described the nested procedures as choosing "the smallest move from the current rules", but
`reasoning/crossfit_shift.py` returned the most positive qualifying shift. Whenever the loosening shift +0.05 also
qualified, it was chosen instead of 0. The code now chooses the smallest |shift| (ties in the order of the grid), and
`crossfit_summary.json` / `crossfit_folds.csv` were regenerated. Effect: nested A eligible-only mean 83.7% → **84.2%**,
nested B 86.0% → **86.2%**; feasibility counts are unchanged (77 and 71). All figures below use the corrected rule.

## 1. Method

- **Splits:** 50 repeats of `StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=repeat)`, stratified by
  diagnosis and grouped by lesion. The two halves of a repeat are disjoint and together cover every lesion once, so
  every lesion is held out exactly 50 times. **The 100 held-out halves are not independent:** halves from different
  repeats share on average 33% of their lesions (Jaccard 0.33, range 0.28-0.39), and all come from the same 1,122
  lesions.
- **Selection (nested):** the shift of the three melanoma terms is chosen on the training half only and scored on the
  held-out half. A needs a training-half melanoma-urgent rate ≥ 85%, B ≥ 89% (development target). Under the
  *strict* policy, both also need training-half malignant referred ≥ 95%. The smallest move qualifies; if none does,
  the half is **infeasible** and no result is invented for it.
- **Fallback (pre-declared, sensitivity analysis only):** the melanoma shift barely changes malignant referral
  (95.9% for every shift from 0 to −0.15; 95.6% at +0.025 and +0.05), so requiring the malignant target to choose a
  melanoma shift ties the choice to something the shift cannot fix. The *decoupled* policy chooses on the melanoma
  target alone, and if the training half cannot reach it at any shift, takes the shift with the highest
  training-half rate (used in 1 half for A and 20 for B). Malignant referral is still scored against 95% on every
  held-out half. This changes how a shift is picked, not the O2 requirement.
- **Fairness checks:** one list of splits, one urgency table per shift, the same image-level denominators (all images
  of the held-out half, as in DERM-15) and the same inclusion rules for every procedure.
- **Fixed shifts** (−0.05, −0.075) were chosen on the full validation set; their held-out numbers are descriptive and
  optimistic, never evidence of generalisation.

## 2. Infeasible halves (strict policy)

| | A (85%) | B (89%) |
|---|---|---|
| Infeasible halves | 23 of 100 | 29 of 100 |
| Infeasible for both A and B | 23 | 23 |
| Infeasible only for this procedure | 0 | 6 |
| First failing check: malignant referred < 95% at every shift | 22 | 9 |
| First failing check: melanoma target unreachable at every shift | 1 (max 84.5%) | 20 (max 84.5-88.9%) |

- Every half infeasible for A is also infeasible for B; B adds 6 halves where the training half cannot reach 89% at
  any shift. (For B the melanoma check is reported first, so some of its 20 also fail the malignant check.)
- **What drives infeasibility:** not class mix or size (training halves have 146 vs 147 malignant images and 46.6 vs
  45.8 melanoma lesions in infeasible vs feasible halves), but **where the hard cases fall**: the 12 malignant images
  the current rules leave at monitor (section 6). Infeasible A halves hold 7-9 of them in the training half (mean 8.3);
  feasible halves hold a mean of 5.3 (max 8).
- Each infeasible half, its reason, and the melanoma and malignant counts in both halves: `infeasible_folds.csv`; every
  half for every procedure and policy: `melanoma_shift_folds.csv`.

## 3. A vs B (held-out halves; melanoma urgent unless stated)

Eligible-only rows use different sets of halves for A and B (77 vs 71); read them only together with the all-halves
columns.

| Procedure / policy | Halves scored | Eligible-only mean (SD) | Empirical 2.5-97.5% of halves | Halves ≥ 85% | Halves < 85% | Infeasible | Both O2 count targets met | Benign urgent, mean |
|---|---|---|---|---|---|---|---|---|
| A strict | 77 | 84.2% (4.9) | 76.3-93.0 | 28 | 49 | 23 | 26 | 17.4% |
| B strict | 71 | 86.2% (5.2) | 76.0-92.4 | 47 | 24 | 29 | 39 | 19.1% |
| A decoupled + fallback | 100 | 86.0% (5.6) | 76.8-95.1 | 49 | 51 | 0 | 47 | 17.9% |
| B decoupled + fallback | 100 | 88.1% (5.6) | 76.8-95.3 | 73 | 27 | 0 | 65 | 19.6% |
| *Fixed −0.05 (descriptive)* | 100 | 86.1% (3.8) | 78.6-93.1 | 60 | 40 | 0 | 57 | 18.3% |
| *Fixed −0.075 (descriptive)* | 100 | 89.1% (3.1) | 83.7-94.1 | 91 | 9 | 0 | 74 | 19.6% |

The "empirical 2.5-97.5%" column is the spread of individual held-out halves, not a confidence interval for the mean.
Malignant referred falls below 95% in 23 halves under every melanoma procedure (it does not depend on the shift).

**Paired on identical halves:**
- Strict, the 71 halves feasible for both: B − A = **+2.5 points** (SD 2.6; empirical 2.5-97.5%: −0.3 to +8.0).
- Decoupled, all 100 halves: B − A = **+2.1 points** (SD 2.5; −0.5 to +8.0); B ≥ A in 97 of 100 halves; benign
  urgent B − A = +1.7 points.

**Does the feasibility difference change the comparison?** Not in direction. B is infeasible more often only because
89% is unreachable in 6 more training halves; on every half where both are feasible, and on all 100 halves under the
decoupled policy, B gives the higher melanoma-urgent rate at about 1.7-2 points more benign urgent. Counting
infeasible halves as failures, B still meets 85% in more halves (47 vs 28 strict; 73 vs 49 decoupled).

## 4. Uncertainty

| Estimate (melanoma urgent) | A strict | B strict | A decoupled | B decoupled |
|---|---|---|---|---|
| Mean of held-out halves | 84.2% | 86.2% | 86.0% | 88.1% |
| Partition level (repeats whose two halves are both feasible, pooled; mean, SD) | 85.7%, 1.0 (27 of 50 repeats) | 88.8%, 1.7 (21 of 50) | 86.0%, 1.0 (50) | 88.1%, 1.8 (50) |
| Nadeau-Bengio corrected 95% CI for the mean | 74.5-94.0 | 75.7-96.7 | 74.9-97.1 | 76.9-99.2 |
| Lesion bootstrap of the whole procedure, mean [95% percentile CI] | 83.4% [71.7, 90.5] | 84.4% [73.8, 90.6] | 86.2% [81.4, 90.6] | 87.5% [83.0, 90.8] |
| Bootstrap: share of infeasible halves, mean [95%] | 31.5% [0, 80] | 35.0% [0, 80] | 0 | 0 |

- **Partition level** removes the within-repeat duplication; its small SD only measures how much the random split
  matters, not sampling uncertainty. Under the strict policy it is computed on a self-selected subset of repeats
  (both halves feasible) and is biased upward (88.8% for B).
- **Nadeau-Bengio** (Nadeau and Bengio, 2003, *Machine Learning* 52:239-281) corrects the variance of repeated
  train/test means for overlap: var = (1/J + n_test/n_train)·s². With halves, n_test/n_train = 1, so the interval is
  about as wide as the spread of single halves; it is conservative and treats each half as having half the data.
- **Lesion bootstrap** (300 resamples of lesions, 5 repeats of the 2-fold procedure each; copies of a lesion kept in
  the same half) repeats the whole selection on resampled validation sets. It is the most direct estimate of the
  procedure's uncertainty, but it assumes validation lesions are representative of future lesions and is itself
  based on 1,122 lesions with 92 melanoma lesions.
- **None of these is a forecast of the sealed-test result.** They describe how the selection procedure behaves on
  resampled validation data.
- **Correction (see `UNCERTAINTY_AND_O2.md`).**
  - Nadeau–Bengio assumes halves correlate at +0.5. Complementary halves actually correlate at −0.76, so it is not a
    valid interval here.
  - The procedure bootstrap re-tunes the rule in every replicate, so it understates the uncertainty of a fixed rule.
  - The primary estimate is now the fixed rule B with a lesion-cluster bootstrap, 89.2% [83.0, 94.5], image level.
    That is an optimistic fixed-rule validation estimate, because B was selected on the same data.
  - Allowing about 1.8 points of selection optimism, the nested validation expectation is about 87%. It is not a
    test-set result. The 82–93% range around it is informal, not a confidence or prediction interval.

## 5. What the evidence supports

- B gives a higher melanoma-urgent rate than A on held-out data, consistently and by about 2-2.5 points, at about
  1.7-2 points more benign urgent. **Supported.**
- B's procedure reaches about 86-88% on held-out validation data on average; the uncertainty around that mean spans
  roughly 83-91% (lesion bootstrap, decoupled) or wider. *[Superseded: that range was too narrow for a fixed rule.
  The figure to use is the nested validation expectation of about 87% (image level), with an informal 82–93% range
  that is not a test-set prediction interval; see `UNCERTAINTY_AND_O2.md`.]* **The full-validation 89.2% is not supported as an expected
  out-of-sample result.**
- Whether B will meet 85% on the sealed test set: **not established.** Plausible, but a result below 85% is well
  within the uncertainty.
- Malignant referral ≥ 95% (image level): **at risk under every melanoma option**; see section 6.

## 6. Malignant referral (separate from the melanoma proposal)

**Definition check.** The current rules refer 281 of 293 malignant **images** (95.9%, Wilson 93.0-97.6). These 293
images come from **176 malignant lesions**. Per lesion: 174/176 (98.9%) have at least one image referred, and 165/176
(93.8%) have every image referred. O2 is worded as "malignant lesions" while DERM-15 counts images; which definition
is meant needs a decision. Nothing is changed here.

**The 12 unreferred images** (`malignant_not_referred.csv`, pseudonymised: cases M01-M12, lesions L01-L11; no HAM
identifiers): 11 melanoma, 1 AKIEC; all at **monitor**.

- All 12 have a benign CNN top class (nevus 5, BKL 4, DF 2, VASC 1). 10 of 12 have P(malignant) ≤ 0.162: only the
  rule "malignancy low → monitor" fires. The CNN sees these as benign; this is a perception limit.
- 2 (P(malignant) 0.218 and 0.236) fire the medium-melanoma and medium-malignancy rules weakly; the defuzzified
  score (27.8, 30.4) stays in the monitor band.
- 9 of the 12 belong to lesions with another image that **was** referred; 2 lesions (one AKIEC, one melanoma with two
  images) have no image referred.
- 840 of 1,210 benign images have P(malignant) at or below the highest of the 12 (0.236).

**Separate rule proposal tested (malignancy terms shifted together, current melanoma terms; same splits; chosen on
the training half only, target 95% malignant referred):**

| | Current rules | Malignancy shift (nested) |
|---|---|---|
| Halves feasible | 100 | 100 (77 chose no shift) |
| Held-out malignant referred, mean | 95.9% | 96.0% (paired gain +0.08 points, max +1.5) |
| Held-out halves below 95% | 23 | 23 |
| Held-out benign referred, mean | 30.2% | 31.3% (+1.0 points) |
| Held-out benign urgent, mean | 16.0% | 16.1% |

The shift adds benign referrals without moving a single held-out half above 95%: the unreferred images have such low
P(malignant) that only a threshold referring most benign lesions would catch them. **No defensible separate referral
rule is proposed.** The options are to record the shortfall as a perception limitation, or to decide the image vs
lesion definition (a definitional decision, not a way to pass).

## 7. Recommendation

B is **sufficiently supported to remain the candidate for approval**, ahead of A and of no change, on two grounds:
it consistently catches more melanomas on held-out data, and its extra benign cost is small and measured. It is
**not** supported as a guarantee of ≥ 85% on test, and it does nothing for the malignant criterion. If approved, the
decision record should state the cross-validated expectation, not 89.2%. 89.2% is an optimistic fixed-rule
validation estimate. The nested validation expectation is about 87% (image level). It is not a guaranteed test-set
result, and its informal 82–93% range is not a test-set prediction interval. This corrects the earlier "83-91% or
wider"; see `UNCERTAINTY_AND_O2.md` and `docs/decisions/derm27-option-b.md`.

## 8. Unresolved risks and limitations

1. Every figure is on the validation set that also chose the model, temperature and threshold; there is no
   untouched development set.
2. The 100 held-out halves overlap; their counts (for example 24 of 71) are not probabilities of a future failure.
3. Each half holds about 83 melanoma images (46 lesions); the test set is about twice that, so single-half spread
   overstates test sampling noise, while the selection noise of choosing on half the data adds the other way.
4. The decoupled fallback is a sensitivity analysis I defined; the strict policy is the one tied to the written
   targets.
5. Malignant referral ≥ 95% (image level) has a two-image margin and fails in about a quarter of held-out halves;
   it cannot be fixed by rules without many more benign referrals.
6. The image vs lesion definition in O2 is unresolved.
7. Breakpoints are tuned to ResNet-18 with T = 1.4213; any change of model or temperature voids this analysis.

## Files

`AUDIT.md` (this report), `audit_summary.json`, `melanoma_shift_folds.csv` (every half, procedure and policy),
`infeasible_folds.csv`, `malignant_not_referred.csv`, `malignancy_shift_folds.csv`.
