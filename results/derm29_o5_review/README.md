# O5 review export (validation only)

`O5_CHATGPT_REVIEW.json`: overall and subgroup metrics (age band, sex, body site, diagnosis) for five validation
prediction sets, with performance gaps, methods, limitations, an O5 assessment and model-card inputs. Built for an
independent review; it is not the O5 result, which comes from the sealed test run (DERM-32). The test split was
not read.

Inputs: `results/derm53_calibration/val_predictions_*.csv` (PR #19), `results/derm14_resnet18_baseline/val_predictions.csv`
(uncalibrated), the validation rows of `splits/splits.csv`, and `results/derm53_calibration/calibration.json`, collected in one
folder. Reproduce:

```
python -m perception.o5_review --inputs <folder> --out raw.json          # ~1 min on a laptop CPU
python -m scripts.o5_review_export --raw raw.json --inputs <folder> --out results/derm29_o5_review/O5_CHATGPT_REVIEW.json
```

The minimum-count rules for reporting a subgroup metric are proposals and need team approval before the test run
(see `metadata.proposed_thresholds_APPROVAL_REQUIRED` in the JSON).
