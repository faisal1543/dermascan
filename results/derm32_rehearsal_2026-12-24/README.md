# Rehearsal of the test run on validation, with the real model and the gate (24 Dec 2026)

**Result: the procedure works from start to end, and the strict pass check says FAIL because of one benign image.** The team
has to accept that difference, or change the criterion, before the freeze. The sealed test set was not opened, and
`results/test_run/` does not exist.

Notebook: `notebooks/derm32_validation_rehearsal.ipynb`, on Kaggle, CPU. The figures were copied from its output by hand;
the raw files stayed in the private notebook. Everything below except the intervals and calibration can be rebuilt from
`refused_images.csv` and the committed validation predictions (`tests/test_rehearsal_record.py`).

| Check | Result | Detail |
|---|---|---|
| Every image processed | pass | 1,503 of 1,503 |
| No failures | pass | 0 |
| Expected refusals | pass | 32 of 32 expected |
| Same recommendation for every assessed image | **FAIL** | 1 of 1,471 differs |
| Probabilities agree | pass | Largest difference 0.0046, limit 0.02 |
| Every promised measure present | pass | |

**The one difference.** `ISIC_0033481`, a nevus, went from routine to monitor. Its saved score is exactly 35.0, the cut-off
between the two. The saved predictions were made on a graphics card and the rehearsal on a processor, so the last digits
differ. The rehearsal ran twice, in two different environments, and gave the same scored outcomes both times:

| | Run 1 | Run 2 |
|---|---|---|
| Code | `9db1a49` | `717cbaf` |
| Python, PyTorch, Pillow | 3.13.18, 2.11.0, 13.0.0 (Kaggle's own) | **3.10.22, 2.7.1, 11.0.0 (the project's pins)** |
| Manifest SHA-256 | `711aa3a890e0…` | `2e8148c75683…` |
| Outcomes SHA-256 | `56654acd7c27…` | `0c1270dbeb9b…` |
| Scored outcomes SHA-256 | `92813b2e2b84…` | `92813b2e2b84…` (same) |

**For the team to decide (PROPOSED, not changed):** allow a different recommendation only where the score is within 0.1 of
a cut-off, and list every such image. The criterion was not changed after seeing this result.

## Results with the gate, as served (validation)

| Measure | Target | Without the gate | With the gate |
|---|---|---|---|
| O2: melanoma lesions urgent | 85% | 79/92 (85.9%) | **79/92 (85.9%**, 95% CI 77.3 to 91.5) |
| O2: malignant lesions referred | 95% | 165/176 (93.8%) | **165/176 (93.8%**, 89.2 to 96.5): not met |
| Melanoma images urgent | | 148/166 | 148/166 (89.2%) |
| Malignant images referred | | 281/293 | 281/293 (95.9%) |
| Benign images urgent | lower is better | 238/1,210 (19.7%) | 233/1,210 (19.3%) |
| O1: balanced accuracy, a refused image counts as wrong | 0.75 | 0.794 | 0.781 (0.747 to 0.814) |
| O1: melanoma recall | 0.75 | 133/166 | 133/166 (80.1%) |
| O5: top-class ECE, assessed images | 0.10 | 0.031 | 0.031 |

- **The gate refused no melanoma.** The 32 refused images are 21 nevi, 9 benign keratoses, 1 vascular lesion and 1 actinic
  keratosis. The counting rule was fixed before this result was known: a refused image counts as referred, never as urgent.
- Melanoma ECE 0.098, malignant ECE 0.110, Brier score 0.282 (seven classes) and 0.085 (melanoma), melanoma AUROC 0.920.
- Against a melanoma cut-off at the same recall, the rules send 5.2 points fewer benign images urgent (95% CI 12.0 fewer to
  2.8 more): not established.

## The real model behind the real server

In both environments the server started with `DERMASCAN_REQUIRE_MODEL=1`, reported `cnn-resnet18-baseline-none-v1` and
`fuzzy-v0.2`, and gave the same result as the rehearsal for four validation images: one urgent, one routine, one monitor
and one refused as blurred. Kaggle's times per case are not O6 results and are not reported.
