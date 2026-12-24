# Sealed test-set protocol (DERM-32, DERM-33)

**Status: DRAFT for the project lead's approval. Nobody runs anything on the test split until this document is
approved, the system is frozen, and the approval is recorded below.** Items marked **[DECIDE]** need a decision.

**Decisions recorded 18 Dec 2026, 22:20 SGT (project lead).** These are design decisions, not the run approval:
1. ResNet-18 only; no test evaluation of ConvNeXt-Small or any other model.
2. O2 counted per lesion, all images, for both criteria (approved).
3. Refused images count as referred for the malignant criterion, never as urgent, and are reported separately (approved).
4. The O5 subgroup minimums in section 4 (approved, with the rationale given there).
5. 95% CIs for the tolerance check.
6. Body-site results are exploratory only.

Rule file: `fuzzy-v0.2`, reviewed and merged 20 Dec (PR #31).

**Changes proposed on 24 Dec 2026, waiting for the team's approval** (audit findings N1, N2 and N5; no target, counting
rule, threshold or subgroup minimum changes):
1. Every input is checked against the freeze manifest before the one-time run is marked as used (sections 1 and 2).
2. The rehearsal has pass criteria that allow for the 32 gate refusals (section 2, step 3).
3. The interval against the threshold baseline matches the threshold again in every resample (section 4, O2).
4. The gate is applied to every triage baseline, so an image it refused is urgent for none of them (section 4, O2).
5. The wording on candidate models names the measure it refers to (section 4, O1).
6. **Open question from the rehearsal of 24 Dec** (`results/derm32_rehearsal_2026-12-24/`): one benign image of 1,471 changed
   level. The saved predictions were made in mixed precision and the served system uses full precision; that alone explains
   it. Five of six checks passed. Proposal: compare with full-precision predictions and keep the check strict
   (`docs/decisions/rehearsal-reference.md`). **The check is unchanged and still says FAIL until the team decides.**

The test split is the 1,503 images (1,118 lesions) marked `test` in `splits/splits.csv`
(SHA-256 `98485423d758cae1ed8b7adf64c3e92d31a6afd4d48de7a26e89355238e34b38`). It is read once.

## 1. What is frozen (and recorded with hashes before the run)

| Item | Frozen value | Recorded as |
|---|---|---|
| Code | tag `v0.9-freeze` on `main` | commit hash |
| Perception model | `cnn-resnet18-baseline-none-v1` (provisional; confirm before the freeze) | spec file `weights/single-resnet18-baseline-none.json` + checkpoint SHA-256 |
| Calibration | temperature scaling, T = 1.4213 (fitted on validation, DERM-26/53) | value in the spec |
| O1 operating point | melanoma if P(mel) ≥ **0.418356** (DERM-26 rule on validation, unrounded), else the most likely other class | `--mel-threshold` of the scoring run, in the manifest |
| Fuzzy rules | **`fuzzy-v0.2`** (`reasoning/rules/rules_v2.json`): DERM-27 Option B + the monotone F3 fix, merged 20 Dec after Abdelrahman's review (PR #31). The validation dry run with it is in `results/derm32_dry_run/` | `version` field + SHA-256 |
| Out-of-scope gate | `fit_ood.py` output for the frozen model (thresholds from validation only) | `.npz` SHA-256 |
| Preprocessing | EXIF transpose, resize 255, centre crop 224, ImageNet normalisation (`perception/inference.py`) | in the code tag |
| Environment | `requirements.txt` (Python 3.10, torch 2.7.1 CPU) | versions of Python, torch, torchvision, Pillow, NumPy and pandas in the manifest; `pip freeze` saved with the outputs |
| Evaluation code | every `.py` file in `evaluation/`, `perception/` and `reasoning/`, plus `evaluation/o2_definition.json` (counting rule) and `evaluation/baselines.json` (validation cut-off of the second threshold baseline) | SHA-256 of each file in the manifest; the definition file also in the approval record |

`python -m evaluation.freeze` writes all of this to `manifest.json`. It refuses uncommitted code, a missing file or a
spec without the gate, and never overwrites a manifest. It has to run on the machine that will do the test run, because
the package versions are part of it.

After the freeze, none of these may change before the test results are published.

**Correction (18 Dec, before approval).** The draft froze the operating point as 0.4184. That is the DERM-26
threshold 0.418356 rounded up for display, and it would drop the 133rd validation melanoma (recall 0.795 instead of
0.801, BA 0.7930 instead of 0.7939; `results/derm32_dry_run/`). The frozen value is the unrounded one. The app does not
use this threshold (urgency comes from the fuzzy layer), so live behaviour is unaffected.

## 2. Procedure

1. **Freeze.** Merge everything needed and tag `v0.9-freeze`. On the machine that will do the run:

   ```
   python -m evaluation.freeze --spec weights/single-resnet18-baseline-none.json --mel-threshold 0.418356 \
       --metadata <HAM10000_metadata.csv> --out results/derm32_rehearsal/manifest.json
   ```
2. **Dry run of the scoring stage on validation.** Done 18 Dec, and again on 24 Dec with every measure of section 4
   (`results/derm32_dry_run/`, from the DERM-53 validation CSV, **without the gate**). It reproduces DERM-26 O1 (BA 0.7939,
   melanoma recall 133/166), DERM-53 ECE (0.031) and the `fuzzy-v0.2` O2 counts: 148/166, 281/293 and 238/1,210 images,
   and 79/92 and 165/176 lesions (all images).
3. **Rehearsal of the whole live path on validation**, with the frozen files, where the weights and images are:

   ```
   python -m evaluation.predict --split val --manifest results/derm32_rehearsal/manifest.json \
       --spec weights/single-resnet18-baseline-none.json --mel-threshold 0.418356 \
       --images <image folder 1> <image folder 2> --metadata <HAM10000_metadata.csv> --out results/derm32_rehearsal
   python -m evaluation.score --split val --predictions results/derm32_rehearsal/val_outcomes.csv \
       --mel-threshold 0.418356 --out results/derm32_rehearsal
   python -m evaluation.rehearsal --run results/derm32_rehearsal \
       --offline results/derm53_calibration/val_predictions_resnet18-baseline-none.csv
   ```

   It passes when all 1,503 images are processed without a failure, exactly 32 are refused by the gate, every assessed
   image gets the same recommendation as offline, and every measure is present. The figures themselves will differ from
   step 2, because 32 images are now refused. **They are reported as they come out**, and the counting rule is not
   changed afterwards. The team reviews `REHEARSAL.md`.
4. **Approval.** Change this file's status line to `**Status: APPROVED`. The definition file is already APPROVED. Copy the
   manifest to `results/test_run/manifest.json`. The project lead then approves in writing, naming the test run, and
   records it in section 7 and in `results/test_run/APPROVAL.json` (`approved_by`, `role: project lead`, `date`, and the
   SHA-256 of this file, the manifest and `evaluation/o2_definition.json`). Nobody else writes that file.
   `evaluation/guard.py` refuses the test split unless all of this matches. It also needs the confirmation phrase on the
   command line, and it allows each stage to run once.
5. **Run the prediction stage once** (`evaluation.predict --split test`). Before it marks the run as used, it checks the
   seal, every file, setting, code file and package version against the manifest, that the model, gate and rules work on a
   generated picture, that all 1,503 images are found and have metadata, and that the output folder is empty. A failed
   check costs nothing: correct it and start again. After that point the run counts. It uses only the frozen live path
   (`EnsemblePredictor.c1`, the same code the API runs), on CPU, in a single process. Every row is on disk before the next
   image starts.
6. **Commit the raw outputs before any metric is computed:** `test_outcomes.csv`, `test_predict_run.json`, the console
   log and `pip freeze`.
7. **Run the scoring stage once** (`evaluation.score --split test`). It accepts only the finished, unchanged output of step
   5 and the frozen settings, and it computes everything before it marks itself as used. Seeds: bootstrap seed 42, 2,000
   resamples. Exit code 2 means that images failed; they count as failures.
8. **Publish every number,** including those that miss their targets. No tuning, re-running or model change afterwards.
9. **If a defect is found after the run:** document it, do not re-run, and ask for approval before any further evaluation.
   Any further run is reported as a second, non-sealed evaluation.

## 3. How each outcome is counted

Every one of the 1,503 test images is in the denominator of every primary metric. Nothing is dropped silently.
An image with no prediction row counts as a technical failure (`missing`). Duplicate rows, rows from another split,
a diagnosis that disagrees with `splits.csv`, or invalid probabilities on an assessed row stop the scoring with an
error. These are pipeline defects: they are reported and fixed in the scoring code, and the model is never re-run.

| Outcome | What it is | O1 (classification) | O2 (urgency) | Reported separately |
|---|---|---|---|---|
| Assessed | gate passed, C1 and C2 produced | as predicted | as recommended | — |
| Cannot assess | gate refused (blurry or out of scope) | counted as **not correct** for its true class (never as correct) | **Approved 18 Dec:** a refused image counts as *referred* (the app says "Cannot assess this image. Refer for specialist review" and requires a reviewer decision with a reason) but **never** as *urgent*, so never as a melanoma sent urgent. A refused benign image counts as *not urgent* and *referred*. Refused images are reported separately per criterion (`refused_images…` in `metrics.json`), together with an assessed-only rate. For blurry images the screen also suggests retaking the photo, so refusals are reported by reason | count and rate by true class, with Wilson CI (coverage) |
| Technical failure | exception or invalid output after one retry | not correct | not urgent, not referred | count and the error messages |
| Invalid input | file does not decode | not expected (all 10,015 images decode, DERM-7); if any, not correct | not urgent, not referred | count |

Secondary analysis: the same metrics on assessed images only, labelled "assessed subset", never as the headline.

**Refusal checks (Maged, 18 Dec, agreed in principle):**
1. The refusal rate for melanoma and the other malignant classes is reported beside the overall rate, and a
   melanoma rate above the overall rate is flagged.
2. A refusal rate above 5% on test is reported as a finding (the thresholds did not carry over) and is never
   re-tuned.
3. The refusal rate is reported by sex, age band and body site.

**O2 counting unit (approved by the project lead, 18 Dec 2026).** The unit is the
lesion (`lesion_id`). A melanoma lesion counts as urgent, and a malignant lesion as referred, only if **every**
one of its images does. Image-level counts and lesion "any image" counts are reported beside it as
supplementary. Refusal and failure outcomes are applied per image first, as in the table above. The rule is in
`evaluation/o2_definition.json` (status APPROVED). On validation the malignant criterion is **not met** under it: 165/176 lesions (93.8%) against 95%. That shortfall is reported, not redefined. Benign urgent is a cost, not a criterion: its headline is image level (or lesion level, any image), because "all images" would understate false alarms.

## 4. Metrics (all on the test split, frozen configuration)

**O1.** Seven-class balanced accuracy and melanoma recall at the frozen operating point, with Wilson CIs and a
lesion-grouped bootstrap CI (2,000 resamples, seed 42); per-class recall, precision and F1 with Wilson CIs;
confusion matrix; melanoma specificity and AUROC of P(mel). Targets: BA ≥ 0.75, melanoma recall ≥ 0.75.
"Beats the ResNet-18 baseline": the served model is the baseline, so this is reported as "not applicable as
written; no candidate was shown better on balanced accuracy, the registered measure, on validation". **Decided: no** second
model on test. Only the frozen ResNet-18 is run. Scoring another model would open a second look at the sealed data and
invite choosing afterwards. On validation, ConvNeXt-Small's balanced accuracy is 0.003 higher (95% CI −0.051 to +0.051),
which shows no difference. Its probabilities are clearly better (Brier score 0.198 against 0.285), and the report says so.

**O2.** With the frozen rule file, counted per lesion as above, with image-level and lesion "any image" counts beside it: share of melanomas urgent (target ≥ 85%), malignant urgent or routine (≥ 95%),
benign urgent; against (a) argmax and (b) a P(mel) threshold. **Decided (as proposed):** the threshold baseline uses the
cut-off matched to the fuzzy layer's melanoma recall on test (operating-point matching for the comparison only) and,
separately, the validation cut-off; the argmax baseline is reported side by side (equal recall cannot be arranged).
Lesion bootstrap for the benign-urgent difference: every resample draws whole lesions of all classes, recounts the fuzzy
layer's urgent melanomas, matches the threshold to that recall again, and only then compares the benign rates
(`reasoning.compare_baselines.rematched_bootstrap`). Fewer benign urgent than the threshold is claimed only if the whole
95% interval is below 0. The gate is applied to all methods, so a refused image is urgent for none of them.

**O5.** Top-label ECE (15 bins) after temperature scaling, target ≤ 0.10, with a lesion bootstrap CI; melanoma
one-vs-rest ECE as supporting evidence. Brier scores are reported beside them. Subgroups are computed in `evaluation/measures.py` with the `perception/o5_review.py` rules: seven-class BA only where
every class has ≥ 5 images, otherwise "not computable"; melanoma sensitivity as TP/total with Wilson CI, image and
lesion level separately; groups under 5 melanomas flagged. Gap judgement: a signed 95% CI excluding 0 = evidence of
a difference; a signed 95% CI within ±5 points = evidence within tolerance; otherwise inconclusive. No single
subgroup result is reported as proof or absence of bias. **Subgroup minimums (approved 18 Dec), and why.**

| Measure | Computed only when | Why this minimum |
|---|---|---|
| Seven-class balanced accuracy | every class has ≥ 5 images in the subgroup | Below 5, one image moves a class recall by 20 points or more, and its 95% Wilson interval spans about 60 points (4/5: 38–96%). The subgroup BA would mostly measure noise |
| Melanoma sensitivity gap | each group has ≥ 10 melanomas; groups under 5 are flagged | At 10, one melanoma is 10 points and 8/10 has a 95% CI of 49–94%. Below that a gap is uninformative. Even at 10 the CI is about ±25 points, so a 5-point tolerance can never be shown |
| ECE gap | each group has ≥ 100 images | 15-bin ECE is biased upward in small samples. **Illustration (not a sufficiency proof):** `python -m evaluation.ece_small_sample` simulates a perfectly calibrated model (true ECE 0). Its mean ECE is 0.20 at 30 images, 0.11 at 100, 0.08 at 200 and 0.05 at 500 (95th percentiles 0.28, 0.16, 0.11 and 0.07). So 100 is a pragmatic floor below which ECE mostly reflects sample size; it is not a demonstrated adequate size |

**When a subgroup is too small:**
- The measure is reported as "not computable" with its n.
- No gap is judged for that subgroup.
- The pre-registered reading is **inconclusive**, never "no disparity".

**Limitations:**
- **ECE simulation limits.** It assumes confidences uniform on [0.3, 1] and perfect calibration. Real confidence
  distributions (mostly high confidences on naevi) and real miscalibration give different bias, so the numbers are
  indicative only.
  - Even at 100 images, a perfectly calibrated model averages ECE 0.11, above the 0.10 target. A subgroup ECE near
    0.10 at about 100 images therefore cannot be read as passing or failing.
  - Subgroup ECEs are reported with their lesion bootstrap CI and n, and are compared descriptively.
  - The O5 ECE judgement uses the whole test split only.
- These minimums are conventions, not power calculations. Passing them does not give enough power to show a 5-point gap is within tolerance; with test-split sizes most comparisons will be inconclusive.
- The under-30 band (and possibly 60+) is expected to be "not computable" for seven-class BA.
- Skin tone is not recorded, so it cannot be evaluated at all.
- Many comparisons are made without correction, so a single CI that excludes 0 is a signal to investigate, not proof of bias.

**Tolerance and body site:**
- Tolerance uses 95% CIs (decided).
- Body-site results are exploratory and are never used for a pass or fail.

**Not on test:** O4 (usability study) and O6 (CPU time: 50 validation images through the API on the demo laptop).

## 5. Outputs

`results/test_run/`: `manifest.json`, `APPROVAL.json`, `test_outcomes.csv` (C1 and C2 per image), `test_predict_run.json`,
`metrics.json` (all of section 4, subgroups included), `outcomes_scored.csv`, `README.md` (every number with its n and CI),
`run.log`, `pip_freeze.txt`. The model card is then updated with the test figures,
keeping the validation figures labelled as such.

## 6. Prohibited

Loading test images or labels for anything but this run; choosing a model, threshold, temperature, rule breakpoint,
OOD threshold or subgroup rule after seeing any test number; running the test split more than once; changing this
protocol after the run.

## 7. Approval

| Role | Name | Date | Manifest SHA-256 |
|---|---|---|---|
| Project lead | | | |
| Reviewer | | | |

The same approval is written to `results/test_run/APPROVAL.json` (procedure step 4); the guard reads that file, not this table.
