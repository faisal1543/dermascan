# Decision record: the served perception model (DERM-26 / DERM-28)

**Status: 18 Dec 2026, 22:20 SGT — the project lead supports ResNet-18 baseline (no TTA) as the FINAL selection under the existing rule (rule 5), subject to the project's formal approval process (team sign-off before the 3 Jan freeze). Maged agreed on DERM-28 (18 Dec). Abdelrahman approved the pull request with this record (#23).** Section 9 (24 Dec) adds evidence that was not in the record when they did, so all three should confirm the choice again. Validation data only; the test
split has not been read. Once decided, record the outcome in `docs/CHANGELOG.md` and update the status here.

## 1. Why a decision is needed

The pre-registered DERM-26 rule (`perception/select_model.py`, committed in `589cf8d` on 6 Dec, before the
results in `f853909` on 7 Dec) picked **ensemble-all** (7 models, 8-view TTA). On the demo laptop it takes
19.9 s per case, so it cannot meet O6 (under 3 s on a CPU laptop). The rule's own CPU check used Kaggle
estimates that were 2.6–5× too optimistic (`results/derm28_timing/README.md`).

## 2. The rule as written

1. Candidates: every model × TTA mode, plus ensemble-all and ensemble-top3 (8-view TTA).
2. Each candidate calibrated by its own temperature (validation NLL).
3. Operating point: the largest melanoma threshold with validation melanoma recall ≥ 0.80.
4. Primary metric: balanced accuracy (BA) at that operating point.
5. Highest BA wins; a candidate within **0.01 BA** that is faster on CPU (under 3 s) is preferred; ties beyond
   that go to the candidate with fewer models.
6. Paired lesion-grouped bootstrap (2,000 resamples) against ResNet-18; a CI that includes 0 = "not shown better".

## 3. Measured candidates (demo laptop: i7-13620H, 6 threads, full C1 with Grad-CAM, median of 20 runs)

| Candidate | Val BA | Mel precision | ECE (after T) | Laptop s / case | Under 3 s |
|---|---|---|---|---|---|
| ensemble-all, 8-view TTA | 0.823 | 0.545 | 0.023 | 19.9 | no |
| ensemble-top3, 8-view TTA | 0.806 | 0.477 | 0.021 | 6.9 | no |
| ConvNeXt-Small 288, 4-view TTA | 0.804 | 0.480 | 0.024 | 3.65 | no |
| **ConvNeXt-Small 288, no TTA** | **0.797** | 0.477 | 0.016 | 1.06 | yes |
| **ResNet-18 baseline, no TTA** | **0.794** | 0.422 | 0.031 | 0.21 | yes |

Every candidate with validation BA above 0.797 is in this table and over 3 s, so no unmeasured candidate could
change the outcome. Timings: `results/derm28_timing/` (PR #20, the 1.06 s and 0.21 s figures are after PR #22's
one-pass path).

## 4. Rule 5 applied to the candidates that meet 3 s

Reproduce with:

```
python -m perception.compare_candidates --inputs results/derm26_selection/eval/*.npz \
    --candidate "convnext-small-288|none" --candidate "resnet18-baseline|none" --candidate "ensemble-top3|dihedral8" \
    --laptop-seconds "ensemble-all|dihedral8=19.9" --laptop-seconds "ensemble-top3|dihedral8=6.9" \
    --laptop-seconds "convnext-small-288|flip4=3.65" --laptop-seconds "convnext-small-288|none=1.06" \
    --laptop-seconds "resnet18-baseline|none=0.21" --out results/derm26_selection/served_candidates.json
```

(the eval files come with PR #19). Output: `results/derm26_selection/served_candidates.json`. The script
re-runs `select_model` and reproduces every BA in `selection.json` exactly.

- Eligible: ConvNeXt-Small no TTA (0.7967) and ResNet-18 no TTA (0.7939).
- They are 0.0028 BA apart, inside the 0.01 near-tie, and ResNet-18 is faster.
- **Rule 5 picks ResNet-18 baseline, no TTA.**

Paired lesion-grouped bootstrap of the BA difference (validation, 1,122 lesions, 2,000 resamples):

| Comparison | BA difference | 95% CI | Reading |
|---|---|---|---|
| ConvNeXt-Small − ResNet-18 | +0.003 | −0.051 to +0.051 | no evidence of a difference |
| ConvNeXt-Small − ensemble-top3 | −0.010 | −0.058 to +0.039 | no evidence of a difference |
| ResNet-18 − ensemble-top3 | −0.013 | −0.050 to +0.033 | no evidence of a difference |

## 5. Downstream consequences (validation)

Per-class recall at the operating point (n per class in brackets):

| Class | ConvNeXt-Small | ResNet-18 |
|---|---|---|
| akiec (50) | 0.680 | 0.580 |
| bcc (77) | 0.818 | 0.883 |
| bkl (165) | 0.830 | 0.521 |
| df (18) | 0.889 | 1.000 |
| mel (166) | 0.801 | 0.801 |
| nv (1,006) | 0.844 | 0.819 |
| vasc (21) | 0.714 | 0.952 |

Same BA, different strengths: ConvNeXt-Small confuses fewer benign keratoses; ResNet-18 catches more
vascular lesions and BCC. The small classes (df, vasc) carry wide uncertainty.

The rule file `fuzzy-v0.1-draft` (untuned; active when this was written) on each model's calibrated outputs (`results/derm53_calibration/`, PR #19). *Superseded for ResNet-18 by `fuzzy-v0.2` (PR #31, merged 20 Dec): 148/166 melanoma images urgent, 281/293 malignant referred, 238/1,210 benign urgent (validation; the nested expectation for melanoma is about 87%).*

**These are image counts. The O2 targets apply to lesions (every image of a lesion must qualify), so this table does not show
whether O2 is met.** Under the active rules, by lesion, on validation: 79/92 melanomas urgent (85.9%, target 85%) and 165/176
malignant lesions referred (93.8%, target 95%), so O2 is not met.

| Images | ConvNeXt-Small | ResNet-18 | O2 target, for lesions |
|---|---|---|---|
| Melanomas urgent | 65.1% (108/166) | 84.3% (140/166) | ≥ 85% |
| Melanomas left at monitor | 34 | 11 | as few as possible |
| Malignant urgent or routine | 85.3% | 95.9% | ≥ 95% |
| Benign urgent | 6.0% | 16.0% | below both baselines |

The rules must be tuned for whichever model is chosen (DERM-27). Feasibility, from a single P(mel) cut-off at
85% melanoma recall: ConvNeXt-Small would flag 14.1% of benign lesions, ResNet-18 19.0%. ConvNeXt-Small's
melanoma probabilities are lower after calibration (T = 2.28; median P(mel) of melanomas 0.61 vs 0.75), so its
breakpoints have to move further.

## 6. Options

| | A. ResNet-18 baseline, no TTA | B. ConvNeXt-Small 288, no TTA |
|---|---|---|
| Follows the pre-registered rule | **Yes** (rule 5) | No: a recorded deviation, justified by a criterion other than BA |
| Val BA | 0.794 | 0.797 (difference not significant) |
| Mel precision at recall 0.80 | 0.422 | 0.477 |
| ECE | 0.031 | 0.016 (both far under 0.10) |
| Laptop time | 0.21 s | 1.06 s |
| Rule tuning needed (DERM-27) | Small (2 melanomas short of 85%) | Large (20 melanomas short) |
| Fewer benign urgent after tuning (est.) | ~19% | ~14% |
| O1 "beats ResNet-18" | Not applicable as stated: the baseline is served; report that no candidate was shown better | Not shown on validation (CI −0.051 to +0.051) |
| Weights to distribute | ~45 MB | larger |

Recommendation for the meeting: **A**, because it follows the rule written before the results and needs the
least re-tuning before the 3 Jan freeze. B is defensible only if the team records, before the test run, that
melanoma precision was preferred over the rule, and accepts the larger DERM-27 effort.

## 7. Limitations

- All numbers are validation numbers on the set that also chose the epoch, temperature, threshold and model;
  they are optimistic. The sealed test run (DERM-32) gives the unbiased figures.
- Laptop timings are medians of 20 runs on one synthetic 600 × 450 image; QR1 asks for the 95th percentile over
  50 validation images, to be measured on the final configuration (tracker R13).

## 8. Decision (to fill in at the meeting)

- Chosen (provisional): ResNet-18 baseline, no TTA (`cnn-resnet18-baseline-none-v1`), temperature scaling T = 1.4213 · Reason: pre-registered rule 5 applied to the candidates that meet 3 s on the demo laptop; selection rule and temperature scaling kept unchanged · Decided by: Alfaisal (project lead) · Date: 18 Dec 2026 · Known limitation recorded: P(mel) over-estimated (melanoma ECE 0.098), see `docs/model_card.md` section 7 · To confirm: before the 3 Jan freeze

## 9. Evidence added on 24 Dec 2026, for the confirmation before the freeze (**PROPOSED**, no change made)

Sections 4 to 6 compare the candidates on balanced accuracy, the registered measure. The independent audit also compared
the **quality of the probabilities**, which the fuzzy rules read directly. Same validation images, same calibration
method, 2,000 lesion resamples
(`results/derm29_probability_quality/`, script `evaluation/probability_quality.py`):

| Measure (lower is better) | ResNet-18, no TTA (served) | ConvNeXt-Small 288, no TTA |
|---|---|---|
| Brier score | 0.285 | **0.198** (difference 0.088, 95% CI 0.060 to 0.115) |
| Melanoma ECE | 0.098 | **0.020** |
| Wrong top class | 20.8% | **13.6%** (difference 7.2 points, 95% CI 4.4 to 9.9) |

- **The wording "no candidate was shown better" holds only for balanced accuracy.** Say "on the registered measure".
- **The rule's answer was close.** Rule 5 prefers ResNet-18 if it is within 0.01 of the best candidate under 3 s. ConvNeXt-Small
  with 4 views (0.804) was left out at 3.65 s. Had it been under 3 s, ResNet-18 would have missed the 0.01 band by
  0.00004, and the rule would have picked ConvNeXt-Small without TTA.

**The choice for the team, before the 3 January freeze:**

| | Keep ResNet-18 | Change to ConvNeXt-Small 288, no TTA |
|---|---|---|
| Why | Follows the rule written before the results; rules, gate and temperature are already fitted to it | Better probabilities |
| Cost | Report the table above and the melanoma calibration limit | A recorded amendment, a new gate fit, re-tuned rules, new laptop timing and a new model card, all on validation, before the freeze |

**Suggested:** keep ResNet-18 and disclose this. There are ten days to the freeze, and a change would restart four pieces of work.

| Confirmed by | Date | Choice |
|---|---|---|
| Alfaisal | | |
| Abdelrahman | | |
| Maged | | |
