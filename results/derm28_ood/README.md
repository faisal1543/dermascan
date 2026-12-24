# DERM-28: out-of-scope check fitted for the served model (ResNet-18)

Owner: Maged. Run on 20 Dec 2026 on Kaggle, notebook "DERM-28 OOD fit ResNet-18" (account majidalshami01, CPU,
no internet), with `python -m perception.fit_ood` from code commit f032d83 (the fit code is unchanged in cfcb200).
Inputs: `alfaisalkhalid/dermascan-weights-v1` (resnet18-baseline.pt, SHA-256 checked: matches the spec),
`kmader/skin-cancer-mnist-ham10000`, and `imbikramsaha/caltech-101` (Caltech 101, CC BY 4.0, 9,145 images, of
which 1,000 were drawn with seed 42). **Train and validation only.** No test image was used and no prediction was made for one; the split file was read and rows of the test split were dropped.

The rule was fixed before the run (`perception/fit_ood.py` docstring, 18 Dec): Mahalanobis on train features, distance
threshold = 99th percentile of validation distances, sharpness threshold = 1st percentile of validation sharpness.
Nothing below was tuned after seeing the numbers.

## Result

| Measure | Value |
|---|---|
| Real validation images refused (any reason) | **2.1%** (32 of 1,503) |
| Blurred copies of 200 validation images refused | **100%** |
| Non-dermoscopic photos (Caltech 101) refused | **54.2%** (542 of 1,000) |
| Separation of validation vs Caltech by distance (AUROC) | **0.979** |
| Distance threshold / sharpness threshold | 1167.1 / 12.54 |

Gate file: `ood-resnet18-baseline.npz`, SHA-256 `a46dfaedc444f12a7b2f3fea9c6ae49fa3fbb53bf9a13a876f890ca85b33107f`, 2,127,544 bytes. Like the checkpoints it is not in git;
it sits next to them in `weights/` and in the notebook's output.

## Reading

- **Blur and real images behave as designed.** Every blurred image is refused, and the share of real validation
  images refused (2.1%) is at the pre-registered level (about 2%).
- **Non-skin photos: only about half are caught.** The distance separates the two sets well (AUROC 0.979), so the
  features carry the signal, but a threshold at the 99th percentile of validation is lenient: 46% of everyday
  photos (for example a hedgehog, a pagoda, an electric guitar) still get a recommendation. **FR4 is therefore not
  met:** its target is 95% of non-dermoscopic photos, and 54.2% were refused. Refusing blurred images is a separate
  result and does not count towards that target. (Corrected 24 Dec 2026; this file said "partly met" before.)
- **Live path check.** The served predictor with this gate gives the same melanoma probabilities as the validation
  CSV for the five SUS images (0.933, 0.004, 0.001, 0.538, 0.667), and all five pass the check. Of 12 random Caltech
  photos, 6 were refused.

## Decision for the team (before the 3 Jan freeze)

The pre-registered rule stays as the reported result. Options, to be agreed and recorded before the test run:

1. **Keep the 99th percentile** and report FR4 as not met, with the 54.2% figure and the limitation in the model card.
2. **Pre-register a stricter operating point now**, for example the 95th percentile of validation distances. It
   refuses about 5% of real images (more "cannot assess" cases) and catches more photos. It would be a recorded change
   made on validation only, before any test data is seen. Its numbers need one more run of this notebook.

My recommendation is 1 for the design report (it is what was planned and run), with 2 discussed as future work,
unless the team prefers to trade 3% more refusals for safety.

## SUS session case 6

`airplanes/image_0049.jpg` from Caltech 101 (distance 1668, refused as out of scope) is the proposed non-skin
photo for usability case 6 and for the PoC video.
