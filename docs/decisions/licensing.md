# Licences: dataset, model weights, source code (QR5 follow-up)

**Status: RECOMMENDATION, 18 Dec 2026.** Nothing has been changed on Kaggle or GitHub. Items marked **CONFIRM** need
the lecturer, or the dataset's own terms page, before any licence is assigned or sharing widened.

## 1. What each artefact is, and its terms

| Artefact | Terms that apply | Evidence | Confidence |
|---|---|---|---|
| **Source code** (this repo) | MIT (`LICENSE`, © the three team members) | Repository | Certain |
| **HAM10000 images and metadata** | Non-commercial use only, with attribution. The project docs record CC BY-NC 4.0. The Harvard Dataverse page (doi:10.7910/DVN/DBW86T) has its own Terms of Use, which must be accepted before downloading | Project docs; dataset mirrors that cite the Dataverse terms ("non-commercial use only"). The Dataverse page could not be fetched from here | **CONFIRM** the exact Dataverse terms, in particular whether they add anything to CC BY-NC (e.g. no redistribution) |
| **Kaggle copy of HAM10000** (used for training) | Should carry the original terms. The Kaggle mirror is a third-party upload | Kaggle dataset page | Use the Dataverse terms as the authority |
| **ImageNet-pretrained ResNet-18 backbone** (torchvision `IMAGENET1K_V1`) | Not stated as a weights licence. Torchvision's code is BSD-3-Clause, and its docs say pre-trained weights may have their own terms derived from the training data, which users must check. ImageNet's terms are non-commercial research | torchvision documentation | Uncertain; treat as non-commercial research |
| **Our trained checkpoints** (`resnet18-baseline.pt` and the others) | No licence assigned yet (Kaggle shows "Unknown") | Kaggle settings page, checked 18 Dec | Whether trained weights are legally a derivative of their training data is unsettled. The conservative position: inherit the most restrictive input terms, i.e. non-commercial, research or educational use, with attribution to HAM10000 (and ImageNet via the backbone) |
| **OOD gate file** (`fit_ood` .npz) | Means and covariances of HAM10000 features. Caltech 101 (CC BY 4.0) is used only to evaluate it | `data/README.md` | Same as the checkpoints |
| **Derm Foundation** (DERM-22 baseline) | Google HAI-DEF terms. Used for comparison only; no Derm Foundation weights or embeddings are in our checkpoints | `data/README.md` | Not part of the release |

## 2. Is sharing the trained weights permitted?

- **Within the team and with the assessors, for this course.** Very likely yes. It is non-commercial and educational,
  attribution is kept, and no images are redistributed (the checkpoints contain parameters, not images). This holds
  unless the Dataverse terms forbid sharing derived models, which is why the terms are a **CONFIRM** item.
- **Publicly** (a public GitHub release or a public Kaggle dataset). Not recommended now. Under CC BY-NC alone it would
  probably be allowed with attribution and an NC notice. But the Dataverse terms and ImageNet's terms are
  unconfirmed, and nothing requires it: the approved proposal asks for a "tagged, reproducible release", not public
  weights.

## 3. Recommendation

1. **Keep the weights private.** Share them only with the team and the assessor once the terms are confirmed
   (item 4). Do not assign a licence on Kaggle yet.
2. **Once confirmed,** label the checkpoints in the dataset README rather than with a broad licence: "Trained on
   HAM10000 (Tschandl et al., 2018; terms: <confirmed terms>) from an ImageNet-pretrained torchvision backbone.
   Provided for SCSE3103 assessment and non-commercial research only. Not a medical device." If Kaggle requires a
   licence choice, pick the one matching the confirmed dataset terms (CC BY-NC 4.0 if the Dataverse terms match it).
3. **Source code stays MIT.** The README states that the data and the weights are not MIT.
4. **To confirm before any access change:**
   - (a) The project lead reads the HAM10000 Terms of Use on Harvard Dataverse and records them in `data/README.md`.
   - (b) The lecturer confirms that sharing the trained weights privately with her for assessment is acceptable, and
     whether the course has rules on distributing models trained on licensed data.
