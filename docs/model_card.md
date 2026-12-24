# DermaScan model card

**Status: provisional.** Describes the perception model selected by the pre-registered DERM-26 rule for the
demo laptop. All performance figures are from the **validation** split; the sealed test set has not been read.
Test results (DERM-32) will replace them and are the only figures to quote as the system's performance.
**Out-of-scope check:** requirement FR4 is **not met** (section 9).

Card describes model_version: `cnn-resnet18-baseline-none-v1`

## 1. Model

| Item | Value |
|---|---|
| Name | DermaScan perception model, ResNet-18 baseline, no test-time augmentation |
| model_version | `cnn-resnet18-baseline-none-v1` (spec `weights/single-resnet18-baseline-none.json`) |
| Checkpoint | `resnet18-baseline.pt`, trained in DERM-14 (Kaggle, 19 Nov 2026, seed 42); kept in a private Kaggle dataset with SHA-256 checksums, not in git |
| Architecture | ResNet-18 (torchvision, ImageNet-1k pre-trained), final layer replaced by dropout 0.3 + linear layer to 7 classes |
| Output | 7 class probabilities in fixed order akiec, bcc, bkl, df, mel, nv, vasc; P(malignant) = mel + bcc + akiec; normalised entropy |
| Calibration | Temperature scaling, T = 1.4213, fitted on validation by negative log-likelihood (DERM-26 / DERM-53) |
| Explanation | Grad-CAM heatmap for the top class |
| Selection | Pre-registered DERM-26 rule 5 on the candidates that meet 3 s on the demo laptop (see `docs/decisions/served-model.md`) |
| Owner | Alfaisal Khalid Abdulaziz Ahmed (perception lead), Group Bravo, SCSE3103 |

## 2. Intended use

- **Purpose:** decision support for triage of a dermoscopic image of a pigmented skin lesion into urgent,
  routine or monitor (NICE NG12 pathways), together with the fuzzy reasoning layer.
- **Users:** clinicians (primary-care doctors). Every recommendation is confirmed or overridden by a named
  reviewer and logged.
- **Not a diagnosis.** The output is a recommendation for a clinician to review.
- **Intended input:** one dermoscopic image of a single skin lesion (JPEG or PNG, up to 10 MB), with optional age
  and body site. **Fill them in when they are known.** They can only raise the urgency, so leaving them blank can
  hide a reason to refer: with both blank, 88 of 1,503 validation images get a less urgent result than with them,
  and melanoma lesions sent urgent fall from 79/92 to 71/92.

## 3. Out of scope

- Patient self-screening, or any use without a clinician deciding.
- Smartphone or clinical (non-dermoscopic) photographs, and non-skin images.
- Diagnosis, treatment decisions, or replacing histopathology.
- **Squamous cell carcinoma, and any other condition outside the 7 HAM10000 classes.** The model has no class for
  them and will give one of its 7 labels instead.
- Skin types, populations and devices not represented in HAM10000.
- Any clinical deployment: this is a course prototype, not a medical device.

## 4. Training data and preprocessing

- **Data:** HAM10000 (Tschandl, Rosendahl and Kittler, 2018); 10,015 dermoscopic images of 7,470 lesions
  from clinics in Austria and Australia. Copy used: Kaggle "Skin Cancer MNIST: HAM10000" (kmader, version 2),
  labelled CC BY-NC-SA 4.0; upstream Harvard Dataverse declares CC BY-NC 4.0. Non-commercial use only
  (`docs/decisions/licensing.md`). No licence has been assigned to this model's weights; they are kept private.
- **Split:** frozen lesion-grouped 70/15/15 split (`splits/splits.csv`): train 7,009, validation 1,503,
  test 1,503 images; no lesion appears in two sets.
- **Training:** class-weighted cross-entropy (weights from the training split only), AdamW (lr 3e-4, weight decay
  0.01), batch 64, cosine schedule, early stopping on validation balanced accuracy (best epoch 12 of 18).
- **Augmentation (training only):** random resized crop (scale 0.7–1.0), horizontal and vertical flips,
  rotation up to 30°; no colour changes (lesion colour is diagnostic).
- **Inference preprocessing:** EXIF orientation applied, resize to 255 px, centre crop 224 px, ImageNet
  normalisation (the same transform as validation).

## 5. Evaluation method

- Validation split, 1,503 images and 1,122 lesions. Image-level metrics; 95% CIs by Wilson score
  (proportions) or a lesion-grouped bootstrap with 2,000 resamples (balanced accuracy, ECE, AUROC).
- **Operating point:** melanoma is predicted when P(mel) ≥ 0.418356, the largest threshold giving validation
  melanoma recall ≥ 0.80 (pre-registered); otherwise the most likely other class. `selection.json` shows it
  rounded to 0.4184. That rounded value would lose one melanoma (recall 0.795), so the unrounded value is the
  frozen one (DERM-32 protocol). In the application, urgency
  comes from the fuzzy layer, not from this threshold.
- The same validation images chose the training epoch, the temperature, the threshold and the model, so every
  figure below is optimistic.

## 6. Performance (validation)

| Measure | Value [95% CI] |
|---|---|
| Balanced accuracy, 7 classes | 0.794 [0.759, 0.826] |
| Melanoma sensitivity | 0.801 (133/166) [0.734, 0.855] (≥ 0.80 by construction) |
| Melanoma specificity | 0.864 (1,155/1,337) [0.844, 0.881] |
| Malignant sensitivity / specificity | 0.870 (255/293) / 0.831 (1,005/1,210) |
| AUROC of P(mel) | 0.921 [0.896, 0.943] |

| Class | Images | Recall | Precision |
|---|---|---|---|
| akiec | 50 | 0.580 | 0.617 |
| bcc | 77 | 0.883 | 0.694 |
| bkl | 165 | 0.521 | 0.754 |
| df | 18 | 1.000 | 0.529 |
| mel | 166 | 0.801 | 0.422 |
| nv | 1,006 | 0.819 | 0.947 |
| vasc | 21 | 0.952 | 0.800 |

No other candidate was shown better than this model **on the registered measure**, balanced accuracy at the chosen
melanoma recall: ConvNeXt-Small 288 scored +0.003 balanced
accuracy (95% CI −0.051 to +0.051) and the 7-model ensemble +0.029 (95% CI −0.013 to +0.064), and neither
ensemble meets 3 s on the demo laptop. **On the quality of the probabilities, ConvNeXt-Small 288 is better:** its Brier
score is 0.198 against 0.285 (difference 0.088, 95% CI 0.060 to 0.115; lower is better) and its melanoma ECE 0.020
against 0.098. The team has to confirm the choice with this in view (`docs/decisions/served-model.md`, section 9).

## 7. Calibration

| Measure | Before scaling | After scaling (served) |
|---|---|---|
| Top-label ECE (15 bins) | 0.076 | 0.031 [0.025, 0.055]; cross-fitted 0.032 |
| **Melanoma one-vs-rest ECE (15 bins)** | — | **0.098** |

**Known limitation: melanoma probability is over-estimated.** Top-label ECE meets the O5 target (≤ 0.10), but
P(mel) is too high: the mean P(mel) is 0.209 while 11.0% of validation images are melanoma, and in every
probability bin fewer images are melanoma than P(mel) suggests (for example, images given P(mel) 0.53–0.60 are
melanoma 22% of the time). Class-weighted training moves probability from nevus to melanoma, and a single
temperature cannot remove a per-class bias.

**Implications for the fuzzy reasoning layer and the screen:**

- The fuzzy rules read P(mel) directly, so their breakpoints are tuned (DERM-27) to this model's inflated
  values. They are valid only for this model and temperature, and must be re-tuned if either changes.
- The melanoma percentage on the review screen overstates the chance of melanoma. It should be read as a model
  score, not as a probability.
- **Active rules: `fuzzy-v0.2`** (`reasoning/rules/rules_v2.json`, merged 20 Dec after Abdelrahman's independent
  review, PR #31). It combines DERM-27 Option B (melanoma terms −0.075) with the F3 safety fix (below).
  Validation, **image level** (supplementary: the O2 targets apply to lesions, below):
  - 148/166 melanoma images urgent (89.2%). This is optimistic, because B was chosen on the same data; the nested
    validation expectation is about 87%.
  - 281/293 malignant images urgent or routine (95.9%). This is not the O2 result.
  - 238/1,210 benign images urgent (19.7%).
- The same, **lesion level**, counting a lesion only if all its images qualify:
  - 79/92 melanoma lesions urgent (85.9%). Target ≥ 85%.
  - 165/176 malignant lesions referred (93.8%). Target ≥ 95%: **not met**.

  The same two counts hold with the out-of-scope gate switched on, as served: it refused no melanoma (rehearsal of 24 Dec,
  pull request #39). Balanced accuracy with the gate is 0.781, because a refused image counts as wrong.

  This is the primary O2 definition, approved by the project lead on 18 Dec. On it, O2 is **not met** on
  validation, because the malignant criterion falls short of 95%. None of these is a test result
  (`docs/decisions/derm27-option-b.md`).
- **Before v0.2** (`fuzzy-v0.1-draft`): 140/166 melanoma images urgent, 281/293 malignant referred, 194/1,210 benign
  urgent; lesion level 75/92 and 165/176.
- Recalibration methods that correct P(mel) (bias correction or vector scaling) bring melanoma ECE to
  0.017–0.040 but lower balanced accuracy to 0.68–0.73; they are not used, because temperature scaling is the
  pre-registered method (`docs/decisions/o5-and-model-investigation.md`).

## 8. Subgroup performance (validation)

| Group | Images | Lesions | Balanced accuracy | Melanoma sensitivity (images) | Melanoma sensitivity (lesions) | Top-label ECE |
|---|---|---|---|---|---|---|
| Female | 643 | 493 | 0.782 [0.724, 0.831] | 0.767 (46/60) | 0.892 (33/37) | 0.041 |
| Male | 848 | 622 | 0.804 [0.757, 0.841] | 0.821 (87/106) | 0.855 (47/55) | 0.038 |
| Age < 30 | 102 | 62 | not computable | 1.000 (3/3), too few to compare | 1 lesion | 0.110 |
| Age 30–59 | 892 | 694 | 0.805 [0.752, 0.863] | 0.790 (64/81) | 0.902 (37/41) | 0.039 |
| Age 60+ | 503 | 360 | not computable | 0.805 (66/82) | 0.840 (42/50) | 0.063 |

- **O5 requirement (unchanged):** balanced-accuracy gap ≤ 5 points across sex and age bands, larger gaps
  explained. **Sex:** female − male = −2.2 points (95% CI −9.0 to +4.1). The point estimate is within 5 points,
  but the interval reaches −9.0, so being within tolerance is **not demonstrated**: the result is inconclusive,
  not a pass. **Age bands:** not computable as written, because seven-class balanced accuracy needs every class
  to have at least 5 images; under 30 has no akiec, bcc or df, and 60+ has 1 vasc.
- **How the intervals are read:** a 95% CI that excludes 0 is evidence that a difference exists; a 95% CI that
  lies entirely within −5 to +5 points is evidence that the gap is within the O5 tolerance. These are different
  questions, and a CI can do neither.
- Melanoma sensitivity shows no age or sex difference whose 95% CI excludes 0, at image level or at lesion level
  (reported separately in the table). This does **not** show that no disparity exists: the intervals are wide
  (about ±15 points).
- Body site (exploratory): balanced accuracy is higher for lower-extremity than upper-extremity images
  (+11.7 points, 95% CI +3.0 to +19.4), the only site comparison whose interval excludes 0 among many made.
- Groups with unknown age (6 images) or sex (12 images) are reported but not compared.
- **Multiple comparisons:** many subgroup comparisons are made without correction; no single subgroup result is
  evidence of demographic bias or of its absence.
- Skin tone is not recorded in HAM10000; performance on darker skin is unknown.

## 9. Known failure modes

- **Malignant lesions the CNN calls benign (a perception limitation).** With the current rules, 12 malignant
  validation images (11 melanoma, 1 akiec, from 11 lesions) are left at monitor. The CNN gives every one of them a
  benign top class (nevus 5, benign keratosis 4, dermatofibroma 2, vascular 1). Ten have P(malignant) ≤ 0.16, and
  840 of the 1,210 benign images score at or below the highest of them (0.236).
- **The reasoning layer cannot reliably compensate, and only at a price.** The rules see only these probabilities. In an exploratory
  check on validation, moving the malignancy terms far enough referred 168 of 176 malignant lesions (95.5%) instead of
  165, and benign images referred rose from 31.5% to 37.9% (`results/derm30_referral_tradeoff/`). Chosen on half of the
  lesions and counted on the other half, referral rose from 93.8% to 94.5% on average, still below 95%. The shortfall is
  therefore partly a choice, and partly a limit of the network: the other lesions look benign to it with high certainty.
  The active rules are unchanged.
- **Rule-layer defect fixed in `fuzzy-v0.2`.** In `fuzzy-v0.1-draft`, floor F3 ("melanoma medium AND age older → at
  least urgent") stopped applying at P(mel) 0.45, before F2 started at 0.50. In that band, an older patient's case
  could drop from urgent to routine as melanoma evidence rose (920 of 2,430 tested input combinations). A
  fine-grid test found it; the original test did not. `fuzzy-v0.2` conditions F3 on "medium or higher" and has 0
  such failures; Abdelrahman's review confirmed 0 of 6,864.
- Benign keratoses are often confused with other classes (recall 0.521).
- Inflated P(mel) (section 7) raises false melanoma calls: melanoma precision 0.422 at the operating point.
- Small classes (df 18, vasc 21 validation images) have very wide uncertainty.
- **Out-of-scope images often get a recommendation. FR4 is not met.** The gate (sharpness and Mahalanobis distance,
  cut-offs fixed on validation beforehand) was tested on separate sets, which must not be added together
  (`results/derm28_ood/`):
  - everyday photos (Caltech 101): 542 of 1,000 refused (**54.2%, target 95%**);
  - artificially blurred validation images: 200 of 200 refused;
  - real validation images, which should pass: 32 of 1,503 refused (2.1%);
  - faces: not tested separately; phone and clinical photos of skin: not tested.
- Grad-CAM shows where the model looked for its top class, which can differ from the class that drove the
  urgency.

## 10. Computational requirements

- CPU only; demo laptop (Intel Core i7-13620H, 6 threads): median 0.21 s per case for the full model output
  including Grad-CAM (20 runs on one 600 × 450 image). The O6 criterion (95th percentile over 50 validation
  images through the API) is still to be measured on the final configuration.
- Model load under 1 s; weights about 45 MB.

## 11. Ethics, safety and human oversight

- A named reviewer decides every case; an override, and any decision on a cannot-assess case, needs a reason.
- DermaScan does not keep the uploaded image; the case log holds only its SHA-256 hash.
- The screen shows the recommendation, the reasons (fired rules), the uncertainty, the heatmap and a
  "decision support only, not a diagnosis" notice.
- HAM10000 benign labels are not all biopsy-confirmed (about 37% of nevi), so some label noise remains.
- Usability (O4) has not yet been evaluated.

## 12. Validation limitations and pending results

- Validation figures are optimistic and are not the O1, O2 or O5 results.
- **Awaiting formal approval:** the DERM-32 test-run approval at the freeze, and the team's formal sign-off of
  this model, which the project lead supports as final. Rule file `fuzzy-v0.2` was reviewed and merged on 20 Dec.
  The lesion-level O2 definition and refusal handling were approved on 18 Dec.
- **Pending work:** sealed test run (DERM-32, after the freeze and approval), the team's decision on the out-of-scope
  gate (DERM-28; FR4 is not met), and O6 latency to the stated criterion.
- **Cannot currently be evaluated:** fairness by skin tone (not recorded), seven-class balanced accuracy for the
  under-30 and 60+ age bands (too few images of some classes), and performance on other dermatoscopes or
  populations.

## 13. Provenance and versioning

| Artefact | Where |
|---|---|
| Training code | `perception/train.py`; notebook `notebooks/derm14_resnet18_baseline.ipynb` |
| Selection | `perception/select_model.py`, `results/derm26_selection/selection.json` |
| Calibration | `results/derm53_calibration/` (DERM-53) |
| Subgroups | `perception/o5_review.py`, `results/derm29_o5_review/` |
| Rules | `reasoning/rules/rules_v2.json` (`fuzzy-v0.2`; v0.1 kept for traceability) |
| Split | `splits/splits.csv` (SHA-256 checked in CI) |

Card version 0.4, 24 Dec 2026 (0.3 → 0.4: FR4 not met with its figures, blank age or site, Brier score and melanoma ECE of the alternative, squamous cell carcinoma out of scope, image storage wording). Card version 0.3, 20 Dec 2026 (0.2 → 0.3: fuzzy-v0.2 active, F3 defect fixed). Card version 0.2, 18 Dec 2026 (0.1 → 0.2: intended input, unrounded operating point, image and lesion O2 figures, proposed DERM-27 change, perception limitation, approvals pending).
