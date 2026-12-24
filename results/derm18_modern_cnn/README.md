# DERM-18: modern CNNs vs the ResNet-18 baseline (validation only)

Kaggle notebook "DERM-18 modern CNN", version 1, 6 Dec 2026, GPU T4 x2, 26 min for both runs.
Same frozen split, augmentation, weighted cross-entropy and metrics as DERM-14; only the backbone and
learning rate change. Early stopping after 6 epochs without a validation gain. No test image was used
and no prediction was made for one; the split file was read and rows of the test split were dropped.
Weights (`best.pt`, with the fitted temperature) stay in the notebook output for DERM-26.

| Run (validation, n = 1,503, argmax) | Balanced accuracy | Melanoma recall [95% CI] | Best epoch | Temperature | ECE before → after |
|---|---|---|---|---|---|
| **ResNet-18 baseline (DERM-14)** | **0.796** | **0.801 [0.73–0.85]** | 12 of 18 | not fitted | not measured |
| ConvNeXt-Tiny (lr 1e-4, bs 48) | 0.787 | 0.614 [0.54–0.69] | 14 of 20 | 1.97 | 0.113 → 0.041 |
| EfficientNet-B0 (lr 3e-4, bs 64) | 0.759 | 0.578 [0.50–0.65] | 7 of 13 | 1.95 | 0.118 → 0.030 |

Per-class recall (n):

| Class (n) | ResNet-18 | ConvNeXt-Tiny | EfficientNet-B0 |
|---|---|---|---|
| akiec (50) | 0.580 | 0.720 | 0.540 |
| bcc (77) | 0.883 | 0.883 | 0.883 |
| bkl (165) | 0.521 | 0.836 | 0.776 |
| df (18) | 1.000 | 0.833 | 0.778 |
| mel (166) | 0.801 | 0.614 | 0.578 |
| nv (1006) | 0.832 | 0.814 | 0.803 |
| vasc (21) | 0.952 | 0.810 | 0.952 |

## Reading
- Neither modern backbone beats ResNet-18 at argmax. ConvNeXt-Tiny is within 0.01 on balanced accuracy
  (inside the noise for n = 1,503) but trades melanoma recall (0.61 vs 0.80) for much better bkl and akiec recall.
- Melanoma recall at argmax is not the O1 measure: O1 uses a validation-tuned melanoma threshold. DERM-26 should
  compare all three at the threshold that gives melanoma recall ≥ 0.75 and pick on balanced accuracy there.
- Temperature scaling brings both new models well under the O5 target (ECE ≤ 0.10). The ResNet-18 checkpoint was
  trained before calibration existed; DERM-26 fits its temperature from the saved validation outputs.
- EfficientNet-B0 peaked early (epoch 7); a lower learning rate may help, but it is the weakest of the three.
