# DERM-27 proposal: fuzzy breakpoints for the provisional served model (ResNet-18)

**Status: PROPOSAL, not applied.** The active rule file `reasoning/rules/rules_v1.json` (`fuzzy-v0.1-draft`) is
unchanged. Validation only (1,503 images, 166 melanomas, 293 malignant, 1,210 benign); the test split was not read.
Input: ResNet-18 calibrated validation outputs, `results/derm53_calibration/val_predictions_resnet18-baseline-none.csv`
(T = 1.4213). Reproduce: `python -m reasoning.sweep_melanoma_shift --predictions <that file> --out results/derm27_proposal`.

## Current rules on ResNet-18 (O2 targets: >= 85% melanomas urgent, >= 95% malignant urgent or routine, fewer benign urgent than the baselines at equal melanoma recall)

- Melanomas urgent: 84.3% (140/166), 2 short of the target (142). Malignant referred: 95.9% (281/293), met.
- Benign urgent: 16.0% (194/1,210); vs the P(mel) threshold at equal melanoma recall: -1.0 points (95% CI -2.5 to +0.5), not clear.
- 26 melanomas not urgent: 9 have P(mel) <= 0.13 and look benign to the CNN (no rule can reach them without flagging
  many benign lesions: a perception limit); 17 have P(mel) 0.15-0.45 and are sent routine by the medium rule.
- Benign urgent cases come mostly from the melanoma-high floor (F2, 141 of 194) because ResNet-18's P(mel) runs high.

## Proposed change

Keep every rule and every other term. Move the three melanoma terms together by one shift (low, medium, high), the
only knob, because the problem is where ResNet-18's P(mel) sits. Selection rule (written before choosing): the
smallest move that meets both O2 count targets; the team decides whether a safety margin is required.

| Shift | Melanoma terms (low / medium / high) | Melanomas urgent | At monitor | Malignant referred | Benign urgent | Fuzzy minus threshold, benign urgent at equal melanoma recall [95% CI] |
|---|---|---|---|---|---|---|
| 0 (current) | (0,0,.10,.25) / (.15,.35,.55) / (.40,.60,1,1) | 84.3% (140) | 11 | 95.9% | 16.0% (194) | -1.0 [-2.5, +0.5] |
| **-0.05 (A: minimal)** | (0,0,.05,.20) / (.10,.30,.50) / (.35,.55,1,1) | **86.1% (143)** | 11 | 95.9% | 18.3% (221) | **-2.2 [-4.1, -0.3]** |
| **-0.075 (B: with margin)** | (0,0,.025,.175) / (.075,.275,.475) / (.325,.525,1,1) | **89.2% (148)** | 11 | 95.9% | 19.6% (237) | **-5.4 [-7.2, -3.5]** |
| -0.10 | (0,0,0,.15) / (.05,.25,.45) / (.30,.50,1,1) | 91.0% (151) | 11 | 95.9% | 20.5% (248) | -6.6 [-8.6, -4.7] |

Cross-fit (choose on half the lesions, score the other half; `sweep.json`): held-out melanoma-urgent rates range
from 78% to 89% depending on the half, because each half has only about 83 melanomas. Option A meets the target by
one melanoma on the full set and will very likely fall below 85% on test; option B leaves about 4 points of margin.

## Trade-offs

- Both options send more benign lesions urgent than today (+2.3 and +3.6 points) but fewer than a plain P(mel)
  threshold at the same melanoma recall, which is what O2 asks.
- Against argmax (83.1% melanomas urgent, 16.1% benign urgent) equal melanoma recall cannot be arranged, because
  argmax has one fixed operating point. Report both numbers side by side; this reading of O2 needs approval.
- The 11 melanomas left at monitor do not move with any shift: they are confident benign predictions.
- Breakpoints are tuned to ResNet-18 with T = 1.4213; if the model or temperature changes, they must be re-tuned.
- Tuned and scored on the same validation set: optimistic. DERM-33 on the test set gives the real O2 result.

Candidate rule files for review: `rules_candidate_mel-0.050.json`, `rules_candidate_mel-0.075.json`.
