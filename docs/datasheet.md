# Data sheet: HAM10000 as used in DermaScan

**Status: DRAFT, 24 Dec 2026.** Follows the questions of Gebru et al. (2021), shortened. Figures come from
`results/eda/summary.md`, `splits/` and the sources named here. To be checked by the data owner (Alfaisal).

## Why it was made, and by whom

- HAM10000 ("Human Against Machine with 10000 training images") was published by Tschandl, Rosendahl and Kittler (2018) to
  train and test classifiers of pigmented skin lesions. DermaScan had no part in collecting it.
- DermaScan uses it to train and evaluate a course prototype. It is not used for anything commercial or clinical.

## What is in it

- 10,015 dermoscopic images of 7,470 lesions, with a diagnosis, how it was confirmed, age, sex and body site.

| Class | Images | Share | Confirmed by histopathology |
|---|---:|---:|---:|
| akiec: actinic keratosis / intraepidermal carcinoma | 327 | 3.3% | 100% |
| bcc: basal cell carcinoma | 514 | 5.1% | 100% |
| bkl: benign keratosis | 1,099 | 11.0% | 70% |
| df: dermatofibroma | 115 | 1.1% | 48% |
| mel: melanoma | 1,113 | 11.1% | 100% |
| nv: melanocytic nevus | 6,705 | 66.9% | 37% |
| vasc: vascular lesion | 142 | 1.4% | 47% |

- **Several images per lesion:** 1,956 of 7,470 lesions (26%) have more than one image, up to 6.
- **Missing values:** age for 57 images, sex for 57, body site for 234.
- **No names or record numbers.** The images are of skin lesions, published by the authors for research.

## Known problems, and what DermaScan does about them

| Problem | Consequence | What was done |
|---|---|---|
| 58:1 class imbalance | Plain accuracy rewards always saying "nevus" (66.9%) | Weighted loss; balanced accuracy and per-class recall |
| Several images of one lesion | A random split would leak lesions between sets | Split by `lesion_id`; CI checks it |
| Only 37% of nevi confirmed by histopathology | Label noise on the benign side | Stated as a limitation |
| Skin tone not recorded; clinics in Austria and Australia | No claim is possible for darker skin | Stated as a limitation |
| Only 7 diagnoses | Squamous cell carcinoma and others cannot be recognised | Stated as out of scope |
| Dermoscopic images only | No evidence for phone or clinical photos | An out-of-scope check exists, but **misses its target** (FR4 not met) |

## How it was prepared

- **Copy used:** Kaggle "Skin Cancer MNIST: HAM10000" (K Scott Mader), version 2. The image folders repeat across the
  dataset; duplicates are identical files.
- **Split:** by lesion, stratified by class, seed 42: train 7,009 images (5,230 lesions), validation 1,503 (1,122), test 1,503
  (1,118). Frozen on 16 Nov 2026; the file's SHA-256 is checked in CI (`splits/`).
- **Training only:** random resized crop (scale 0.7 to 1.0), flips, rotation up to 30°. No colour changes.
- **Every image, at inference:** EXIF orientation, short side to 255 px, centre crop 224 px, ImageNet normalisation.

## Who may use it, and how

- Upstream (Harvard Dataverse, doi:10.7910/DVN/DBW86T): CC BY-NC 4.0. The Kaggle copy is labelled CC BY-NC-SA 4.0. DermaScan
  follows both: non-commercial, with attribution, and no images in this repository (`docs/decisions/licensing.md`).
- **The test split is sealed.** It is used once, after the freeze and a written approval (`docs/test-protocol.md`).
- **Do not use it** to claim performance on other populations, devices, diagnoses or photo types.

## A second, small data set

Caltech 101 (Li et al., 2022; CC BY 4.0): up to 1,000 everyday photos, seed 42, used only to measure how many non-skin
photos the out-of-scope check refuses. It was not used to set the cut-off.

## References

- Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). Datasheets for
  datasets. *Communications of the ACM*, 64(12), 86–92. https://doi.org/10.1145/3458723
- Li, F.-F., Andreeto, M., Ranzato, M., & Perona, P. (2022). *Caltech 101* (Version 1.0). CaltechDATA. https://doi.org/10.22002/D1.20086
- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic
  images of common pigmented skin lesions. *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161
