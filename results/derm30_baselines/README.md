# The active rules against simpler triage methods (DERM-30, DERM-33)

Rules `fuzzy-v0.2` on the served model's calibrated validation outputs (ResNet-18, T = 1.4213). Validation only,
**without the out-of-scope gate**. No test image or prediction was used. Run on 24 Dec 2026:

```
python -m reasoning.compare_baselines --out results/derm30_baselines \
    --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv
```

Files: `comparison.md` (tables), `comparison.csv` (every count with its interval), `paired.json` (paired differences,
lesion counts, agreement) and `melanomas_not_urgent.csv`.

## What it shows

- **Against a melanoma threshold at equal melanoma recall (the O2 criterion): not established.** The rules send 5.3
  points fewer benign images urgent (19.7% against 25.0%). The 95% interval runs from 12.0 points fewer to 2.9 more.
  The interval resamples whole lesions and matches the threshold again in every resample. The earlier method kept the
  threshold fixed and gave an interval that was too narrow (audit finding N5).
- **Against the top class (argmax): more melanomas urgent, at a cost.** 89.2% against 83.1% of melanoma images, and
  19.7% against 16.1% of benign images. Equal melanoma recall cannot be arranged for argmax, so this is a side-by-side
  comparison and not a win.
- **Against plain rules: the fuzzy grading changes little (audit finding N9).** The plain rules are the same rules, with
  the same inputs, age and body site. Each term is simply true from half membership up. They were derived from the rule
  file and not tuned.
  - The recommendation is the same for 1,436 of 1,503 images (95.5%), and the urgent-or-not answer for 1,482 (98.6%).
  - The grading sends 3 more melanoma images and 18 more benign images urgent.
  - Per lesion, plain rules reach 78 of 92 melanoma lesions urgent (84.8%) and 167 of 176 malignant lesions referred
    (94.9%). The fuzzy layer reaches 79 of 92 (85.9%) and 165 of 176 (93.8%).
  - Plain rules refer more benign images: 35.1% against 31.5%.

## How to argue for the fuzzy layer

Not on accuracy: these results do not show a clear gain from the grading itself. Its case rests on what it provides by
design: a graded score, no hard jump at a cut-off, and rules that a GP can read and that each carry a source. Most of
the difference from the threshold baseline comes from the rules and the extra inputs (age, site, the other cancers),
which a plain-rules system would share.

**O2 on validation is NOT MET:** 165 of 176 malignant lesions (93.8%) are referred, against a target of 95%.
