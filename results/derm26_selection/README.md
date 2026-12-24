# DERM-26: model selection on validation (pre-registered rule)

Run: Kaggle notebook "DERM-26 model selection P100" (interactive "Run all", GPU T4 x2, 7 Dec 2026, 3 h 10 min),
code at commit 589cf8d (`perception/select_model.py`, `perception/evaluate_runs.py`). Background "Save & Run All"
runs stayed queued for over 10 hours that day, so the identical notebook was run as an interactive session.
Validation only (n = 1,503 images, 1,122 lesions). No test image was used and no prediction was made
for one; the split file was read and rows of the test split were dropped (Ground rule 2).

## Result

**Balanced accuracy 0.823 at melanoma recall 0.801** for the pre-registered winner, an equal-weight ensemble of
all seven checkpoints with 8-way rotation/reflection TTA (threshold P(mel) ≥ 0.3205). O1 target (≥ 0.75) and the
team's 0.80 goal are met on validation.

| | Winner: ensemble-all, dihedral8 | Runner-up: ensemble-top3, dihedral8 | Best single: ConvNeXt-Small 288, flip4 | Baseline: ResNet-18, no TTA |
|---|---|---|---|---|
| BA at threshold | **0.823** | 0.806 | 0.804 | 0.794 |
| Melanoma recall / precision | 0.801 / 0.545 | 0.801 / 0.477 | 0.801 / 0.480 | 0.801 / 0.422 |
| ECE (after T) | 0.023 | 0.021 | 0.024 | 0.031 |
| CPU s per case (Kaggle CPU, est.) | 5.90 | 2.71 | 0.94 | 0.08 |

Honest reading:
- **Not statistically shown better than the baseline.** Paired lesion-grouped bootstrap of BA (winner − ResNet-18):
  +0.029, 95% CI −0.013 to +0.064 (2,000 resamples). The gain is plausible but within validation noise; repeated
  model choice on one validation set is also mildly optimistic. Only the sealed test run (DERM-32) is unbiased.
- **Precision improves clearly:** at the same melanoma recall, the ensemble raises melanoma precision from 0.42 to
  0.55 (fewer benign lesions flagged as melanoma), and bkl recall from 0.52 to 0.79.
- **O6 conflict:** the winner's estimated 5.9 s per case on Kaggle's CPU is over the 3 s target. The rule's tie-break
  only considers candidates within 0.01 BA, and none of those was under 3 s, so the winner stands under the rule.
  ensemble-top3 (0.806, 2.71 s) meets both the 0.80 goal and O6. The team should decide at the next meeting
  (latency is measured on the demo laptop for O6, which may be faster or slower than Kaggle's CPU).
- **Weights:** the four new checkpoints were lost with the first interactive session. They were rebuilt on 7 Dec
  with persisted output (see "Rebuild run" below) and are now in the notebook's `/kaggle/working/dermascan/runs/`.
  The rebuild reproduced every metric above, so the ensemble can be served from those weights (DERM-28).

## Rebuild run (7 Dec 2026)

The rebuild used the same notebook and code, with Persistence set to "Files only" so the weights stay with the
notebook. It ran in three interactive sessions: the morning one was stopped on purpose after ConvNeXt-Small 288,
and an afternoon one timed out from inactivity after the last two models had finished. The training cells now skip
a run whose `runs/<name>/metrics_val.json` already exists (train.py writes that file only when training ends), so
a stopped session resumes with Run all. Evaluation and selection were then run on all seven checkpoints.

The result is the same as the first run. Every balanced accuracy, melanoma recall and precision, ECE, temperature
and threshold in the table matches to three decimals, as do the per-class recalls and the bootstrap. Training uses
seed 42 and a pinned environment, so this is expected. Only the CPU estimates moved, by up to 0.1 s (timing noise):

| Candidate | BA at threshold | CPU s, first run | CPU s, rebuild |
|---|---|---|---|
| ensemble-all, dihedral8 (winner) | 0.823 | 5.90 | 5.97 |
| ensemble-top3, dihedral8 | 0.806 | 2.71 | 2.64 |
| ConvNeXt-Small 288, flip4 | 0.804 | 0.94 | 0.93 |

- ensemble-top3 members: ResNet-18 384, ConvNeXt-Tiny 384 and the ResNet-18 baseline (the three best single
  models by BA at threshold with dihedral8). All three round to 0.788; unrounded they are 0.78793, 0.78791 and
  0.78782, just ahead of ConvNeXt-Small 288 at 0.78614. Same members as the first run, because the scores match.
  Because the margins are this small, top-3 membership should not be read as a real ranking.
- `selection.json` (in this folder) is the machine-readable output used to build the ensemble spec
  (`python -m perception.ensemble --selection results/derm26_selection/selection.json ...`).
- Overall, BA stays above 0.80 on validation at melanoma recall 0.80 for both the winner and the top-3 ensemble.

## Full selection output (`perception.select_model`)

Rule: melanoma threshold = largest with validation recall >= 0.80; pick on balanced accuracy at that threshold; within 0.01 BA prefer the faster candidate (CPU < 3 s).

| Candidate | TTA | BA at threshold | Mel recall | Mel precision | Argmax BA | ECE | T | CPU s (est.) |
|---|---|---|---|---|---|---|---|---|
| ensemble-all **(winner)** | dihedral8 | 0.823 | 0.801 | 0.545 | 0.832 | 0.023 | 0.62 | 5.90 |
| ensemble-top3 | dihedral8 | 0.806 | 0.801 | 0.477 | 0.815 | 0.021 | 0.75 | 2.71 |
| convnext-small-288 | flip4 | 0.804 | 0.801 | 0.480 | 0.797 | 0.024 | 2.13 | 0.94 |
| convnext-small-288 | none | 0.797 | 0.801 | 0.477 | 0.784 | 0.016 | 2.28 | 0.35 |
| resnet18-baseline | none | 0.794 | 0.801 | 0.422 | 0.796 | 0.031 | 1.42 | 0.08 |
| resnet18-baseline | flip4 | 0.791 | 0.801 | 0.426 | 0.793 | 0.021 | 1.33 | 0.18 |
| resnet18-384 | dihedral8 | 0.788 | 0.801 | 0.455 | 0.783 | 0.021 | 1.29 | 0.78 |
| convnext-tiny-384 | dihedral8 | 0.788 | 0.801 | 0.475 | 0.783 | 0.018 | 1.53 | 1.80 |
| resnet18-baseline | dihedral8 | 0.788 | 0.801 | 0.396 | 0.798 | 0.028 | 1.29 | 0.30 |
| convnext-small-288 | dihedral8 | 0.786 | 0.801 | 0.445 | 0.783 | 0.023 | 1.99 | 1.73 |
| convnext-tiny | dihedral8 | 0.784 | 0.801 | 0.392 | 0.780 | 0.023 | 1.81 | 0.70 |
| resnet18-384 | flip4 | 0.784 | 0.801 | 0.421 | 0.788 | 0.030 | 1.32 | 0.45 |
| effnet-b3-300 | dihedral8 | 0.782 | 0.801 | 0.518 | 0.779 | 0.022 | 1.64 | 0.87 |
| convnext-tiny-384 | flip4 | 0.780 | 0.801 | 0.452 | 0.781 | 0.019 | 1.62 | 1.00 |
| convnext-tiny | flip4 | 0.779 | 0.801 | 0.373 | 0.785 | 0.037 | 1.88 | 0.40 |
| convnext-tiny-384 | none | 0.776 | 0.801 | 0.417 | 0.784 | 0.023 | 1.68 | 0.40 |
| convnext-tiny | none | 0.772 | 0.801 | 0.361 | 0.787 | 0.041 | 1.97 | 0.17 |
| resnet18-384 | none | 0.765 | 0.801 | 0.393 | 0.780 | 0.015 | 1.39 | 0.20 |
| effnet-b3-300 | flip4 | 0.765 | 0.801 | 0.475 | 0.765 | 0.020 | 1.81 | 0.49 |
| effnet-b0 | flip4 | 0.760 | 0.801 | 0.317 | 0.771 | 0.032 | 1.65 | 0.20 |
| effnet-b0 | none | 0.749 | 0.801 | 0.300 | 0.759 | 0.029 | 1.96 | 0.10 |
| effnet-b3-300 | none | 0.742 | 0.801 | 0.454 | 0.768 | 0.024 | 2.09 | 0.21 |
| effnet-b0 | dihedral8 | 0.726 | 0.801 | 0.308 | 0.764 | 0.022 | 1.50 | 0.32 |

**Winner:** `ensemble-all|dihedral8` (members: convnext-small-288, convnext-tiny-384, convnext-tiny, effnet-b0, effnet-b3-300, resnet18-384, resnet18-baseline; threshold 0.3205).
Highest BA overall: `ensemble-all|dihedral8`.

Paired lesion-grouped bootstrap vs the ResNet-18 baseline (no TTA, same threshold rule):

- `ensemble-all|dihedral8`: BA difference +0.029 (95% CI -0.013 to +0.064, 1122 lesions, 2000 resamples): not shown different

Per-class recall of the winner:

| Class | n | Recall [95% CI] | Precision |
|---|---|---|---|
| akiec | 50 | 0.700 [0.56-0.81] | 0.700 |
| bcc | 77 | 0.909 [0.82-0.96] | 0.795 |
| bkl | 165 | 0.788 [0.72-0.84] | 0.726 |
| df | 18 | 0.833 [0.61-0.94] | 1.000 |
| mel | 166 | 0.801 [0.73-0.85] | 0.545 |
| nv | 1006 | 0.870 [0.85-0.89] | 0.969 |
| vasc | 21 | 0.857 [0.65-0.95] | 0.750 |

Caveat: the threshold is tuned and scored on the same validation set, so validation melanoma recall is >= 0.80 by construction. CPU seconds are estimated on Kaggle's CPU (forward passes x TTA + Grad-CAM overhead); the O6 number is measured on the demo laptop. The test set was not read.

## New single runs (argmax, validation; also in `experiments/log.csv`)

| Run | Epochs (best) | BA | Mel recall [95% CI] | T | ECE before → after |
|---|---|---|---|---|---|
| ConvNeXt-Tiny 384 | 24 (16) | 0.784 | 0.693 [0.62–0.76] | 1.68 | 0.074 → 0.023 |
| ConvNeXt-Small 288 | 26 (18) | 0.784 | 0.608 [0.53–0.68] | 2.28 | 0.089 → 0.016 |
| EfficientNet-B3 300 | 22 (14) | 0.768 | 0.663 [0.59–0.73] | 2.09 | 0.088 → 0.024 |
| ResNet-18 384 | 20 (12) | 0.780 | 0.705 [0.63–0.77] | 1.39 | 0.060 → 0.015 |

Note: the notebook's last cell copied only ResNet-18 384's metrics into `derm26_selection/` (IPython expanded `$r`
from the earlier Python loop); fixed in the notebook (`$$r`). The numbers above come from each run's own files.
