# Quality of the probabilities: served model against the alternative (validation)

1,503 validation images of 1,122 lesions, calibrated probabilities. Lower is better in every column. Rebuild: `python -m evaluation.probability_quality --out results/derm29_probability_quality`.

| Model | Brier score (7 classes) | Melanoma ECE (15 bins) | Wrong top class |
|---|---|---|---|
| ResNet-18, no TTA (served) | 0.285 | 0.098 | 20.8% |
| ConvNeXt-Small 288, no TTA | 0.198 | 0.020 | 13.6% |

**Served minus alternative** (paired lesion bootstrap, 95% CI): Brier +0.088 (+0.060 to +0.115); wrong top class +7.2 points (+4.4 to +9.9).

Balanced accuracy, the registered measure, does not separate them (0.794 and 0.797). What to do about it is a team decision: `docs/decisions/served-model.md`, section 9.
