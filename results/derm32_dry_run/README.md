# DERM-32 scoring: val split

1,503 images, 1,122 lesions. Predictions: `results/derm53_calibration/val_predictions_resnet18-baseline-none.csv` (SHA-256 99547c6bc370). Rules: fuzzy-v0.2. Melanoma operating point P(mel) >= 0.418356.

**O2 primary definition: lesion_all_images (APPROVED).** Approved.

| O2 criterion | Image level | Lesion level, any image | Lesion level, all images | Target |
|---|---|---|---|---|
| melanoma urgent | 89.2% (148/166; 95% CI 83.5-93.0) | 94.6% (87/92; 95% CI 87.9-97.7) | 85.9% (79/92; 95% CI 77.3-91.5) | 85% |
| malignant referred | 95.9% (281/293; 95% CI 93.0-97.6) | 98.9% (174/176; 95% CI 96.0-99.7) | 93.8% (165/176; 95% CI 89.2-96.5) | 95% |
| benign urgent | 19.7% (238/1210; 95% CI 17.5-22.0) | 16.9% (160/946; 95% CI 14.7-19.4) | 12.5% (118/946; 95% CI 10.5-14.7) | lower is better |
| benign referred | 31.5% (381/1210; 95% CI 28.9-34.2) | 25.9% (245/946; 95% CI 23.2-28.8) | 20.8% (197/946; 95% CI 18.4-23.5) | lower is better |

Benign rows: the headline is **image level** (or lesion level, any image). Counting a benign lesion only when all its images are urgent would understate false alarms, so that column is never the benign headline.

**O1.** Balanced accuracy 0.7939 (lesion bootstrap 95% CI 0.7590-0.8254); melanoma recall 80.1% (133/166; 95% CI 73.4-85.5). Every image counts; refused or failed images are never correct.

**Coverage.** {'assessed': 1503, 'cannot_assess': 0, 'technical_failure': 0, 'invalid_input': 0, 'missing': 0}; refusal rate 0.0% (0/1503; 95% CI 0.0-0.2).

**O5.** Top-label ECE (15 bins, assessed images): 0.0306.

**Probability quality** (1,503 assessed images). ECE: top class 0.0306 (95% CI 0.0248 to 0.0543), melanoma 0.0981 (95% CI 0.0789 to 0.1166), malignant 0.1119 (95% CI 0.0915 to 0.133). Brier score: seven classes 0.2855 (95% CI 0.2586 to 0.3139), melanoma 0.0838 (95% CI 0.0732 to 0.095). Melanoma AUROC 0.9209 (95% CI 0.8978 to 0.9421). The top-class ECE says nothing about the melanoma probability the rules read.

| Triage method (gate applied to all) | Melanoma images urgent | Benign images urgent |
|---|---|---|
| Rules | 89.2% (148/166) | 19.7% (238/1210) |
| Top class (argmax) | 83.1% (138/166) | 16.1% (195/1210) |
| P(mel) threshold, matched to the rules' melanoma recall | 89.2% (148/166) | 25.0% (302/1210) |
| P(mel) threshold, fixed from validation | 89.2% (148/166) | 25.0% (302/1210) |

Benign urgent, rules minus matched threshold: -5.3 points (95% CI -12.0 to +2.9). Fewer benign urgent than the threshold is **NOT established**.

- Balanced accuracy by sex: female minus male -2.2 points (95% CI -9.5 to +4.0): inconclusive.
- Melanoma sensitivity by sex: female minus male -5.4 points (95% CI -21.7 to +10.5): inconclusive.
- Balanced accuracy by age band: inconclusive: fewer than two groups meet the minimum counts.
- Melanoma sensitivity by age band: 30-59 minus 60+ -1.5 points (95% CI -17.2 to +13.4): inconclusive.

No target is declared met from this file alone: read each figure with its CI and the protocol.

## Reproduce

```
python -m evaluation.score --split val \
    --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv \
    --out results/derm32_dry_run --mel-threshold 0.418356 --rules reasoning/rules/rules_v2.json
```

**These figures leave out the out-of-scope gate.** The offline CSV has no gate, so every image counts as assessed. The
served system refuses 32 of these 1,503 images (`results/derm28_ood/`), and a refused melanoma never counts as urgent.
So the served system's O2 figures will differ, and the melanoma figure (79 of 92) has a margin of one lesion. The live-path
rehearsal gives the figures with the gate on (`results/derm32_rehearsal/`, protocol section 2, step 3).

The rules are the active `fuzzy-v0.2` (PR #31). This dry run covers the scoring stage only. Regenerated on 24 Dec 2026
with the complete set of measures; every earlier figure is unchanged. Validation only: no test image or prediction was used.
