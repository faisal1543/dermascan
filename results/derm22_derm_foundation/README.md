# DERM-22: Derm Foundation embeddings + linear classifier (validation only)

Owner: Alfaisal. Run on Kaggle, notebook "DERM-22 Derm Foundation linear probe", Version 2 (17–18 Dec 2026,
commit ba25b41 of `perception/derm_foundation.py`). **Validation only.** No test image was used and no prediction was made for one; the split file was read and rows of the test split were dropped.

- Frozen `google/derm-foundation` (BiT-M ResNet101x3, 6,144-d embeddings at 448 × 448) for the 7,009 train and
  1,503 validation images. Then a balanced logistic regression on standardised embeddings, with C chosen by
  lesion-grouped 5-fold CV on train, and the same scoring as DERM-26 (temperature by validation NLL,
  melanoma threshold = largest with recall ≥ 0.80).
- **Cost:** the published model is compiled for CPU only, so the GPU cannot be used. Embedding took 467 min
  (~3.3 s per image on the CPUs of a Kaggle GPU machine) and the whole run 8.6 h.

## Result

`comparison.md` has the full table. Balanced accuracy at melanoma recall ≥ 0.80:

| Model | BA | Mel precision |
|---|---|---|
| Derm Foundation + logistic regression | **0.720** | 0.334 |
| ResNet-18 baseline (DERM-14, no TTA) | 0.794 | 0.422 |
| ConvNeXt-Small 288, no TTA (served candidate, DERM-28) | 0.797 | 0.477 |
| ensemble-top3 | 0.806 | 0.477 |
| ensemble-all | 0.823 | 0.545 |

## Reading

- **Derm Foundation with a linear classifier is clearly worse than our fine-tuned CNNs on HAM10000.** It is
  7.4 points below even the ResNet-18 baseline, with a paired lesion bootstrap 95% CI of −13.7 to −1.4 points, so
  the difference is statistically clear. It is 10.3 points below ensemble-all. Melanoma precision is the lowest
  of all (0.334): at the same melanoma recall it raises the most false alarms.
- **This is the expected kind of result.** A frozen general-purpose embedding with a linear head is cheap to
  train but cannot adapt to HAM10000's dermoscopy images. Derm Foundation was built mainly from clinical
  (non-dermoscopic) photos according to its model card, while our CNNs were fine-tuned end-to-end on this data.
- **Calibration is fine** (ECE 0.031 after temperature scaling), so the gap is in discrimination, not confidence.
- **Caveat:** CV picked C = 0.0003, the smallest value in the grid, so a stronger penalty might gain a little.
  The gap to the CNNs (7–10 points) is far larger than such tuning usually buys.
- **Decision:** Derm Foundation is not used in the served model. It is reported in the design report as a
  baseline that was tried and ruled out, which answers "why not just use a medical foundation model?" with
  evidence.

## Files

- `comparison.md`: the run's full output (table, bootstraps, per class).
- `result.json` (incl. the CV balanced accuracy for each C) and `val_predictions.csv` (calibrated validation C1
  CSV) stay in the Kaggle output of Version 2, `derm22_results.zip`
  (https://www.kaggle.com/code/alfaisalkhalid/derm-22-derm-foundation-linear-probe/output). They are not committed
  because Derm Foundation is not used downstream; every number above comes from that run's log.
