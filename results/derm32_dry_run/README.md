# DERM-32 scoring: val split

1,503 images, 1,122 lesions. Predictions: `results/derm53_calibration/val_predictions_resnet18-baseline-none.csv` (SHA-256 99547c6bc370). Rules: fuzzy-v0.1-draft. Melanoma operating point P(mel) >= 0.418356.

**O2 primary definition: lesion_all_images (PROPOSED).** It is a proposal, not an approved requirement change; the other two counts are supplementary.

| O2 criterion | Image level | Lesion level, any image | Lesion level, all images | Target |
|---|---|---|---|---|
| melanoma urgent | 84.3% (140/166; 95% CI 78.0-89.1) | 92.4% (85/92; 95% CI 85.1-96.3) | 81.5% (75/92; 95% CI 72.4-88.1) | 85% |
| malignant referred | 95.9% (281/293; 95% CI 93.0-97.6) | 98.9% (174/176; 95% CI 96.0-99.7) | 93.8% (165/176; 95% CI 89.2-96.5) | 95% |
| benign urgent | 16.0% (194/1210; 95% CI 14.1-18.2) | 14.2% (134/946; 95% CI 12.1-16.5) | 9.7% (92/946; 95% CI 8.0-11.8) | lower is better |
| benign referred | 30.2% (366/1210; 95% CI 27.7-32.9) | 25.2% (238/946; 95% CI 22.5-28.0) | 19.4% (184/946; 95% CI 17.1-22.1) | lower is better |

**O1.** Balanced accuracy 0.7939 (lesion bootstrap 95% CI 0.7590-0.8254); melanoma recall 80.1% (133/166; 95% CI 73.4-85.5). Every image counts; refused or failed images are never correct.

**Coverage.** {'assessed': 1503, 'cannot_assess': 0, 'technical_failure': 0, 'invalid_input': 0, 'missing': 0}; refusal rate 0.0% (0/1503; 95% CI 0.0-0.2).

**O5.** Top-label ECE (15 bins, assessed images): 0.0306.

No target is declared met from this file alone: read each figure with its CI and the protocol.

## Reproduce

```
python -m evaluation.score --split val \
    --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv \
    --out results/derm32_dry_run --mel-threshold 0.418356 --rules reasoning/rules/rules_v1.json
```

The input CSV comes with PR #19 (DERM-53). This dry run covers the scoring stage only. The offline CSV has no
out-of-scope gate, so every image is "assessed". The live-path dry run (`evaluation.predict`) still has to run on
the demo laptop or Kaggle once the gate is fitted (protocol section 2, step 2). Validation only; the test split was
not read.
