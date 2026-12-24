# DERM-22: Derm Foundation + linear classifier vs the CNNs (validation)

Validation n = 1,503. Classifier C = 0.0003 (lesion-grouped 5-fold CV on train). Temperature 0.7622. No test image was used and no prediction was made for one.

| Model | BA at mel recall ≥ 0.80 | Mel precision | Argmax BA | ECE |
|---|---|---|---|---|
| Derm Foundation + logistic regression | **0.720** | 0.334 | 0.724 | 0.031 |
| resnet18-baseline (no TTA) | 0.794 | 0.422 | | |
| ensemble-top3 | 0.806 | 0.477 | | |
| ensemble-all | 0.823 | 0.545 | | |

Paired lesion-grouped bootstrap of BA (Derm Foundation minus each model, 2,000 resamples):

- vs resnet18-baseline (no TTA): -0.074 (95% CI -0.137 to -0.014): lower
- vs ensemble-top3: -0.086 (95% CI -0.153 to -0.029): lower
- vs ensemble-all: -0.103 (95% CI -0.164 to -0.050): lower

Per class (at the threshold):

| Class | n | Recall | Precision |
|---|---|---|---|
| akiec | 50 | 0.520 | 0.406 |
| bcc | 77 | 0.779 | 0.625 |
| bkl | 165 | 0.582 | 0.671 |
| df | 18 | 0.778 | 0.519 |
| mel | 166 | 0.801 | 0.334 |
| nv | 1006 | 0.723 | 0.964 |
| vasc | 21 | 0.857 | 0.857 |
