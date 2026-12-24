# DERM-15: fuzzy layer v1 against the baselines (validation)

Owner: Abdelrahman. Run on 17 Dec 2026 with `python -m reasoning.compare_baselines` on the DERM-14
ResNet-18 validation outputs (`results/derm14_resnet18_baseline/val_predictions.csv`, raw softmax). Rules
`fuzzy-v0.1-draft` with placeholder breakpoints. **Validation only.** No test image was used and no prediction was made for one; the split file was read and rows of the test split were dropped.

Files: `comparison.md` (table and O2 check), `comparison.csv` (every number with n and 95% Wilson CI),
`melanomas_not_urgent.csv` (the 26 melanomas the fuzzy layer did not send urgent, for failure analysis).

> **Correction, 24 Dec 2026 (audit finding N5).** This page used to say that the fuzzy layer sends 2.1 points fewer
> benign lesions urgent than the threshold, with a 95% CI of 0.7 to 3.5. That interval kept the matched threshold
> fixed and resampled benign lesions only. With the threshold matched again in every lesion resample, the interval is
> **5.9 fewer to 3.1 more**, so an advantage over the threshold is **not established**. The point estimate and every
> count are unchanged. These are the retired rules `fuzzy-v0.1-draft`; the active rules are compared in
> `results/derm30_baselines/`. Regenerate with `--rules reasoning/rules/rules_v1.json --out results/derm15_fuzzy_v1`.

## Result

| Method | Melanomas urgent | Malignant urgent or routine | Benign urgent |
|---|---|---|---|
| Fuzzy v1 (untuned) | 84.3% (140/166) | **93.9%** (275/293) | **16.0%** (194/1,210) |
| Argmax (urgent if top class is malignant) | 83.1% (138/166) | 87.4% (256/293) | 16.1% (195/1,210) |
| Threshold on P(mel), at the fuzzy layer's melanoma recall | 84.3% (140/166) | 51.2% (150/293) | 18.1% (219/1,210) |

95% Wilson CIs are in `comparison.md`.

## Reading

- **Against the threshold baseline at equal melanoma recall (the O2 comparison), an advantage is not established.** The
  fuzzy layer sends 2.1 points fewer benign lesions urgent on these images, but the 95% interval runs from 5.9 fewer to
  3.1 more. The threshold baseline does miss most BCC and akiec lesions (51% of malignant lesions referred), because it
  looks at P(melanoma) only. The fuzzy layer's BCC and akiec rules (R3, R4) refer them as routine.
- **Against argmax:** benign urgent is the same (−0.1 points, CI −1.2 to +1.1). The fuzzy layer refers more
  malignant lesions (93.9% vs 87.4%) and sends slightly more melanomas urgent (140 vs 138).
- **O2 targets are narrowly missed on validation before tuning:** melanomas urgent 84.3% (target 85%, i.e. 2
  melanomas short) and malignant referred 93.9% (target 95%). The breakpoints are still placeholders.

## What DERM-27 should change (validation only)

1. **Near misses at the urgent cut-off.** 4 of the 26 missed melanomas score 60.2–64.5, just under 65.
   For P(mel) around 0.44–0.46, R2 (medium → routine) fires fully while R1 (high → urgent) fires weakly, so the
   centroid lands just below the cut-off. Candidates: start "melanoma high" lower, or lower the urgent cut-off.
   Each has to be checked against the benign urgent rate.
2. **Melanomas the CNN calls benign with confidence.** 10 of the 26 have P(mel) < 0.08 and low uncertainty. No rule
   can catch these without sending many benign lesions urgent. This is a perception limit, to be reported in failure
   analysis, and it is where the DERM-26 ensemble (higher melanoma precision) should help.
3. **Tune on the model that will be served.** These are raw ResNet-18 probabilities. The breakpoints should be
   tuned on the selected model's temperature-scaled validation outputs (DERM-26/28), which needs that model's
   validation C1 CSV in `results/`.

## Engine changes in this PR

- `reasoning/fuzzy.py` reads the offline CSV's `p_<class>` columns (as well as `prob_<class>` and the live `probs`).
- C2 `inputs` now include `uncertainty_term` (low / medium / high from the rule file), which the review screen already
  reads, so the screen no longer depends on copied cut-offs.
