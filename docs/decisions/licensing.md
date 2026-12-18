# Licences: dataset, model weights, source code (QR5 follow-up)

**Status: RECORD OF FINDINGS, 18 Dec 2026 (revised 23:00).** Nothing has been changed on Kaggle or GitHub, and no
licence has been assigned to our weights. Open questions are listed in section 5.

## 1. Where our HAM10000 copy came from (verified 18 Dec)

| Item | Value |
|---|---|
| Source we used | Kaggle dataset **"Skin Cancer MNIST: HAM10000"**, uploader **K Scott Mader** (`kmader`), https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 |
| Version | **Version 2** (2.9 GB). Folders `HAM10000_images_part_1` and `HAM10000_images_part_2`, `HAM10000_metadata.csv`, `hmnist_*` CSVs and two more items. Last updated about 8 years ago, as shown on 18 Dec 2026 |
| How it was used | Attached as an input to every training notebook. For example, `notebooks/derm14_resnet18_baseline.ipynb` says "dataset HAM10000 (kmader) attached", and `notebooks/derm22_derm_foundation.ipynb` says "Skin Cancer MNIST: HAM10000 (kmader)". Only the images and `HAM10000_metadata.csv` were used; the `hmnist_*` files were not |
| Licence label on the Kaggle page | **CC BY-NC-SA 4.0** (the page's "License" field) |
| Upstream source named on the Kaggle page | Harvard Dataverse, doi:10.7910/DVN/DBW86T, and the ISIC 2018 challenge |
| Upstream licence declaration | Harvard Dataverse DBW86T, version 4 (released 2023-02-07; first published 2018-06-04). Its Terms of Use field holds the **Creative Commons Attribution-NonCommercial 4.0 International Public License (CC BY-NC 4.0)**, read through the Dataverse API (`/api/datasets/:persistentId/versions/:latest?persistentId=doi:10.7910/DVN/DBW86T`). Only the beginning of that field was read; whether anything follows the licence text is **not yet checked** |

## 2. The two declarations, recorded separately

- **Upstream (rights holders: Tschandl, Rosendahl, Kittler; ViDIR Group, Medical University of Vienna): CC BY-NC
  4.0.** It permits sharing and adapting for non-commercial purposes, with attribution.
- **Kaggle mirror (uploader: K Scott Mader): CC BY-NC-SA 4.0.** It adds ShareAlike: adapted material that is
  shared must carry the same or a compatible licence.
- **Not established:** what authority the uploader had to choose a licence, whether the label was meant to cover
  the original images or only the uploader's own additions (for example the `hmnist_*` CSVs), and which declaration
  binds a user who obtained the files through Kaggle. **This record does not treat either declaration as overriding
  the other.** Until that is resolved, the project complies with both: non-commercial use, attribution, and no
  sharing of adapted material under terms incompatible with ShareAlike.

## 3. Other inputs

| Artefact | Terms | Status |
|---|---|---|
| Our source code | MIT (`LICENSE`, © the three team members) | Established |
| torchvision ResNet-18 ImageNet weights (`IMAGENET1K_V1`), our starting point | torchvision's code is BSD-3-Clause. Its docs say pre-trained weights may carry their own terms from their training data, and users must check them. ImageNet allows non-commercial research and education | No explicit weights licence found. Our use is non-commercial education |
| Caltech 101 (OOD evaluation only) | CC BY 4.0 (`data/README.md`) | Established |
| Derm Foundation (DERM-22 baseline only) | Google Health AI Developer Foundations terms | Not part of any release |

## 4. Our trained checkpoint and ShareAlike

- **Established.**
  - The checkpoint holds learned parameters, not images.
  - It was produced only for a non-commercial university course.
  - Both declarations require attribution and non-commercial use.
  - No licence has been assigned to the checkpoint.
- **Depends on whether the checkpoint is "Adapted Material".** CC 4.0 defines that as material "derived from or
  based upon the Licensed Material … in a manner requiring permission under the Copyright and Similar Rights held
  by the Licensor".
  - If it **is** adapted material, ShareAlike (under the Kaggle label) would govern any sharing of it.
    Non-commercial and attribution would apply under both declarations.
  - If it is **not** (for example, if the parameters are not a copyright-relevant adaptation of the images), the
    dataset licences would not attach to it as such. Their terms would still govern the use of the images to
    train it.
  - Whether trained model weights are adapted material is **legally unsettled**, and the licence text does not
    answer it.
- **Therefore:** CC BY-NC-SA is **not** applied to the checkpoint, and **no claim is made** that sharing it,
  privately or publicly, is permitted. It stays in the private Kaggle dataset `alfaisalkhalid/dermascan-weights-v1`
  (owner plus one team viewer).

## 5. Open questions and who can answer them

| Question | Who |
|---|---|
| Does the course allow, or require, the trained weights to be shared privately with the lecturer for assessment? Does it have rules on models trained on licensed data? | Lecturer |
| Does anything follow the CC BY-NC 4.0 text in the Dataverse Terms of Use? | Read the full Terms tab on Harvard Dataverse (project lead, or the next session) |
| What did the Kaggle uploader's CC BY-NC-SA label cover, and on what authority? | Kaggle dataset owner (K Scott Mader), via the dataset's discussion page |
| May trained weights be shared, and under which licence? | HAM10000 rights holders: Philipp Tschandl (corresponding author, ViDIR, Medical University of Vienna) |

Until these are answered:
- the checkpoint stays private;
- no access change is made;
- no licence is assigned;
- the release relies on the SHA-256 identification and private storage described in `qr5-weights.md`.
