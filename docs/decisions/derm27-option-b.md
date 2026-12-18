# Decision record: DERM-27 melanoma rule adjustment (Option B)

**Status: PROPOSED, NOT APPROVED.** Decision-maker: project lead (Alfaisal Khalid Abdulaziz Ahmed).
Evidence: `results/derm27_proposal/` (README.md, audit/AUDIT.md, audit/UNCERTAINTY_AND_O2.md). All figures are from
validation data with ResNet-18 at T = 1.4213. The sealed test set has not been accessed.

## Proposal

- **Preferred option: B, subject to approval.** Move all three melanoma membership terms down by 0.075:
  - low (0, 0, .025, .175)
  - medium (.075, .275, .475)
  - high (.325, .525, 1, 1)
- **Alternatives considered.**
  - A (−0.05). Its in-sample margin is one melanoma, and on held-out halves it falls below 85% more often than not.
  - No change. It is at 84.3% on validation, below the target.
- **Why B over A.** On the same held-out halves, B catches 2.1–2.5 points more melanomas than A (B ≥ A in 97 of 100
  halves). The extra benign cost is about 1.7 points.

## Expected validation performance and uncertainty

- **The 89.2% (148/166) is optimistic.** It was measured on the same data used to choose B, so it is not the
  expectation.
- **Realistic expectation: about 87% of melanoma images urgent.**
  - Nested cross-validation puts the selection optimism at about 1.8 points; the plausible range of point estimates is
    85–88%.
  - The approximate 95% range for the true rate is 82–93%: a lesion-cluster bootstrap of the fixed rule, shifted for
    optimism. This is informal and probably understates the uncertainty.
- **Uncertainty estimates not used.**
  - Nadeau–Bengio intervals (75.7–96.7 and 76.9–99.2) are not valid here. They assume halves correlate at +0.5, but
    complementary halves actually correlate at −0.76.
  - The procedure bootstrap (83.0–90.8) re-tunes the rule in every resample, which understates the uncertainty of a
    fixed rule.
- **Chance of failing on test.** Even with B, an observed sealed-test result below 85% has roughly a 1-in-5 chance
  (between about 1 in 10 and 2 in 5, depending on the true rate). Approving B does not mean O2 is expected to be met.
- **Targets are unchanged.** The O2 target stays at 85%. The 89–90% figure is a provisional validation development
  target only. Argmax (83.1% melanomas urgent, 16.1% benign urgent) is reported as a separate fixed operating point;
  no equal-recall comparison with it is claimed.

## Cost: more benign lesions sent urgent

- **On validation.** Benign images marked urgent rise from 16.0% (194/1,210) to 19.6% (237/1,210). That is +43 images,
  or about 36 more urgent referrals per 1,000 benign images.
- **Against a plain P(mel) threshold.** At the same melanoma recall, B still sends 5.4 points fewer benign images
  urgent [95% CI 3.5–7.2].
- **On held-out halves.** Benign urgent is 19.1–19.6% for the B procedure, against 17.9% for the A procedure.

## Unresolved: the malignant referral criterion

- **B does not change it.** Malignant referral is identical under A, B and no change.
- **What O2 says versus what is measured.** O2 says "≥ 95% of malignant lesions"; DERM-15 counts images.
  - Image level: 95.9% (281/293).
  - Lesion level, any image referred: 98.9% (174/176).
  - Lesion level, all images referred: 93.8% (165/176).
- **Recommended primary metric:** lesion level, all images referred. It **does not meet 95%** on validation.
- **Approval needed whatever is chosen.** Either the O2 wording is amended, or the lesion-level definition is
  recorded as an approved clarification and evaluation-method change.
- **Melanoma must use the same definition.** If lesion level is chosen, the 85% melanoma criterion should be read the
  same way. Under "all images", B gives 85.9% (79/92): above 85% by one lesion.
- **Whether O2 is met is not claimed** under any definition.

## Perception limitation

- **The 12 unreferred malignant images (11 lesions) are not a rule problem.** Each has a benign CNN top class (nevus 5,
  BKL 4, DF 2, VASC 1), and 10 of the 12 have P(malignant) ≤ 0.162. 840 of the 1,210 benign images score at or below
  the highest of the 12 (0.236).
- **A separate test of the malignancy rules confirmed this.** Shifting those rules gained +0.08 points held out, at
  +1.0 point more benign referrals, and left as many halves below 95% as before.
- **B also leaves 11 melanomas at "monitor".** They are confident benign predictions, so the shift does not move them.
- **Proposed treatment.** Record this as a ResNet-18 perception limitation in the model card and the report. Neither
  B nor any rule change addresses it.

## What has not changed

- **Active rules.** `reasoning/rules/rules_v1.json` is unchanged. B exists only as an experimental file in
  `results/derm27_proposal/`.
- **Model and application.** Model weights, temperature, model selection, thresholds, fuzzy rules and application
  behaviour are all unchanged.
- **Repository state.** Nothing has been merged, no pull request is open, and nothing has been deployed.

## Approvals needed before anything changes

1. B, A or no change.
2. The O2 counting definition: image level, or lesion level and which version. The same definition should apply to
   the melanoma and malignant criteria, and it must be recorded before the test freeze.
3. Whether to record the malignant shortfall as a perception limitation.

**If B is approved,** the steps are:

- add B as a new versioned rule file (not an edit of `rules_v1.json`) and switch to it;
- re-run the tests;
- update the model card and design report with the expectations above;
- then freeze the protocol before the sealed test.
