# Decision record: DERM-27 melanoma rule adjustment (Option B)

**Status, 24 Dec 2026: the rules are active; the formal sign-off is still open.**

- **Active in the code since 20 Dec 2026.** Option B, together with the F3 monotonicity fix, is rule file
  `fuzzy-v0.2` (`reasoning/rules/rules_v2.json`), merged in PR #31.
- **Who agreed, as far as the record shows.** The project lead supported it and merged it. Abdelrahman reviewed it
  independently and approved it on GitHub on 20 Dec 2026 (Malaysia time). Maged's agreement is not recorded.
- **So this is not recorded as a decision of all three members.** The last section says what is missing.

This branch had stayed off `main`, so the evidence behind the active rules could not be read there. The sections below
are the record of 18 December. Where they say "proposed" or "not active", the status above is newer.

- **Decision-maker:** project lead (Alfaisal Khalid Abdulaziz Ahmed). Project-lead decisions dated 18 Dec 2026 are
  recorded below, pending formal approval.
- **Evidence:** `results/derm27_proposal/` (README.md, audit/AUDIT.md, audit/UNCERTAINTY_AND_O2.md).
- **Scope of the figures:** every figure is from **validation** data, ResNet-18 at T = 1.4213. The sealed test set has
  not been accessed.
- **Metric level:** every metric below is labelled **image level** (denominator: images) or **lesion level**
  (denominator: lesions).

## Update, 18 Dec 2026, 22:20 SGT (project lead)

| Item | Status |
|---|---|
| Option B, combined with the F3 monotonicity fix, as rule file `fuzzy-v0.2` | **Supported by the project lead; still PROPOSED.** Waiting for Abdelrahman's independent review of PR #31, which must cover the F2/F3 defect, the 2,430-combination check, the regression tests, image vs lesion results, and B vs the fix separately. Not merged |
| O2 primary definition: lesion level, all images, both criteria | **APPROVED** (project lead). Implemented in `evaluation/o2_definition.json` and `docs/test-protocol.md` (PR #26). Malignant 165/176 (93.8%) is still below 95% |
| Refused images: referred for the malignant criterion, never urgent, reported separately | **APPROVED** (project lead). App behaviour checked: the app says "Cannot assess… Refer for specialist review" and requires a reviewer decision with a reason |
| Missed malignant cases as a perception limitation | Recorded (model card, PR #25) |

**New finding (DERM-30).** The current rules v0.1 have a QR2 monotonicity defect: F3 switches off before F2 switches on, so the
urgency falls as P(mel) rises in 920 of 2,430 tested combinations. The fix is independent of Option B (`results/derm30_rules_v2/`
on PR #31).

## Project-lead decisions (18 Dec 2026), pending formal approval

1. **Option B is the preferred proposal.** It stays proposed: it is not activated, and the current rules are not
   changed.
2. **O2 primary definition, for both criteria: lesion level, all images referred.** Image level and lesion level
   "any image referred" are kept as supplementary metrics. The counting rule is written out below.
3. **The missed malignant cases are recorded as a perception-model limitation.** See the section below.

## Proposal

- **Option B.** Move all three melanoma membership terms down by 0.075:
  - low (0, 0, .025, .175)
  - medium (.075, .275, .475)
  - high (.325, .525, 1, 1)
- **Alternatives considered.**
  - **A (−0.05).** On full validation its image-level margin is one melanoma image. On held-out halves it is below 85%
    more often than not.
  - **No change.** 84.3% image level, below the target.
- **Why B over A.** On the same held-out halves (image level), B catches 2.1–2.5 points more melanomas than A. B is at
  least as good as A in 97 of 100 halves. It costs about 1.7 points more benign images sent urgent.

## Validation performance and uncertainty (melanoma urgent)

| Estimate | Image level | Lesion level, all images | How to read it |
|---|---|---|---|
| Fixed rule B on full validation | 148/166 = 89.2%, lesion-cluster bootstrap 83.0–94.5 | 79/92 = 85.9%, Wilson 77.3–91.6 | **Optimistic fixed-rule validation estimate**: B was selected using the same validation data |
| Nested cross-validation | **about 87%** (point estimates 85–88%) | not computed | **Nested validation expectation.** Not a guaranteed or predicted test-set result |
| Informal range around the nested expectation | about 82–93% | — | Descriptive only. **Not a formal confidence interval or test-set prediction interval**; it probably understates the uncertainty |

- **Whether the sealed test will fall below 85% cannot be reliably estimated** from the validation evidence. A test
  result below 85% is plausible. Approving B does not mean O2 is expected to be met.
- **Uncertainty methods not used.**
  - Nadeau–Bengio intervals (75.7–96.7 and 76.9–99.2) are invalid for this design. They assume the two halves of a
    split correlate at +0.5; the two complementary halves actually correlate at −0.76.
  - The procedure bootstrap (83.0–90.8) re-tunes the rule in every resample, which understates a fixed rule's
    uncertainty.
  - Both stay in the audit as sensitivity analyses.
- **Targets are unchanged.**
  - The O2 target stays at 85%.
  - 89–90% (image level) is a provisional validation development target only.
  - Argmax (83.1% melanoma images urgent, 16.1% benign images urgent) is reported as a separate fixed operating point.
    No equal-recall comparison with it is claimed.

## Cost: more benign images sent urgent (image level)

- **Validation, full set.** 16.0% (194/1,210) rises to 19.6% (237/1,210). That is +43 images, or about 36 more urgent
  referrals per 1,000 benign images.
- **Against a plain P(mel) threshold** at the same melanoma recall: B is 5.4 points lower, **but the difference is not
  established: 95% CI from 12.1 points lower to 2.8 points higher.**
  - Corrected 24 Dec 2026. The interval printed here before (3.5–7.2 lower) kept the threshold fixed while resampling,
    which leaves out most of the uncertainty. The corrected one matches the threshold again in every resample
    (2,000 lesion resamples, `rematched_bootstrap` in `reasoning/compare_baselines.py`, PR #38).
  - The active rules (B plus the F3 fix) give 5.3 points lower, 95% CI from 12.0 lower to 2.9 higher
    (`results/derm30_baselines/`, PR #38).
- **Held-out halves.** 19.1–19.6% for the B procedure, against 17.9% for the A procedure.

## O2 definition and the malignant referral shortfall

**Primary definition: lesion level, all images referred, for both criteria.**

- **Unit.** A lesion is a HAM10000 `lesion_id`. Each image is scored on its own by the served pipeline; the app does not
  combine images.
- **Melanoma criterion.** A melanoma lesion counts as urgent only if **every** image of that lesion is `urgent`.
- **Malignant criterion.** A malignant lesion (mel, bcc or akiec) counts as referred only if **every** image of that
  lesion is `urgent` or `routine`.
- **Denominators.** All lesions of that diagnosis: 92 melanoma and 176 malignant in validation.
- **Interval.** Wilson 95%, computed over lesions.
- **Full counting rule and code references:** `UNCERTAINTY_AND_O2.md`, section 7.
- **Open before unsealing.** How images the system declines to assess count on test has to be settled in the DERM-32
  protocol, under the same rule.

**Malignant referral: the shortfall.** B does not change it; it is identical under A, B and no change.

| Malignant referred | Result | Wilson 95% | Role |
|---|---|---|---|
| Lesion level, all images | **165/176 = 93.8%** | 89.2–96.5 | **Primary: fails the 95% target on validation** |
| Image level | 281/293 = 95.9% | 93.0–97.6 | Supplementary |
| Lesion level, any image | 174/176 = 98.9% | 96.0–99.7 | Supplementary |

**O2 is not claimed to pass.** For melanoma under the primary definition:

- the current rules reach 75/92 = 81.5% (fails);
- B would reach 79/92 = 85.9%, above 85% by one lesion on the point estimate only.

The definition change is an evaluation-method change. It must go through formal approval and be recorded in the
requirement or the DERM-32 test protocol before the test freeze.

## Perception-model limitation (the missed malignant cases)

- **What was missed.** Under the current rules, 12 malignant images are not referred: 11 melanoma and 1 akiec. All
  were sent to "monitor". They belong to 11 lesions, which are exactly the 11 lesions that fail the all-images
  criterion. In 2 of those lesions no image is referred at all.
- **The CNN calls every one of them benign.** Their top classes are nevus 5, BKL 4, DF 2 and VASC 1. Ten of the 12 have
  P(malignant) ≤ 0.162. 840 of the 1,210 benign images score at or below the highest of the 12 (0.236).
- **Downstream fuzzy-rule changes cannot reliably correct this.**
  - The fuzzy layer only sees the CNN's probabilities, and these images look like benign lesions to it.
  - Shifting the malignancy rules (tested in nested evaluation) gained +0.08 points held out, at +1.0 point more benign
    referrals. It left as many halves below 95% as before.
  - No melanoma shift from 0 to −0.15 moves the 11 melanoma images either.
- **Limitation to record:** the ResNet-18 perception model assigns confident benign predictions to some malignant
  lesions. Fixing that needs perception changes, not rule changes. The limitation goes into the model card and the
  final report; the model card change will be made on its own branch.

## What has not changed

- **Active rules.** `reasoning/rules/rules_v1.json` is unchanged. B exists only as an experimental file in
  `results/derm27_proposal/`.
- **Model and application.** Model weights, temperature, model selection, thresholds, fuzzy rules and application
  behaviour are unchanged.
- **Repository state.** Nothing has been merged, no pull request is open, and nothing has been deployed. The sealed
  test set has not been accessed.

## Still needed for formal approval

**Open on 24 Dec 2026:** Maged's agreement to all three items is not recorded. Write the
name and date here only after each person has confirmed it.

| Item | Alfaisal | Abdelrahman | Maged |
|---|---|---|---|
| 1. Option B with the F3 fix (`fuzzy-v0.2`) | Supported, merged #31 | Approved #31 | Not recorded |
| 2. O2 counted per lesion, all images | Approved 18 Dec | Approved PR #26, which holds the definition | Not recorded here |
| 3. Perception limitation stated in the model card and report | Recorded in #25 | Approved PR #25 | Not recorded here |

1. Formal approval of Option B.
2. Formal approval of the lesion-level, all-images definition. Record it in O2 or the DERM-32 protocol, together with
   the rule for images the system declines to assess.
3. Formal acknowledgement of the perception limitation in the model card and the report.

**After approval:**

- add B as a new versioned rule file (not an edit of `rules_v1.json`) and switch to it;
- re-run the tests;
- update the model card and design report, using the wording of this record;
- freeze the protocol before the sealed test.
