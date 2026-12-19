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

No target is declared met from this file alone: read each figure with its CI and the protocol.

## Reproduce

```
python -m evaluation.score --split val \
    --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv \
    --out results/derm32_dry_run --mel-threshold 0.418356 --rules reasoning/rules/rules_v2.json
```

The rules are the active `fuzzy-v0.2` (PR #31). This dry run covers the scoring stage only. The offline CSV has no
out-of-scope gate, so every image is "assessed". The live-path dry run (`evaluation.predict`) still has to run on
the demo laptop or Kaggle once the gate is fitted (protocol section 2, step 2). Validation only; the test split was
not read.
