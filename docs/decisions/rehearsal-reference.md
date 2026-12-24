# What the rehearsal compares with (decision 10)

**Status: PROPOSED, 24 Dec 2026. Nothing is changed. All three members have to agree before the freeze.**

## The question

The rehearsal requires the same recommendation as the saved validation predictions for every assessed image. It says FAIL
for one benign image of 1,471, `ISIC_0033481` (a nevus): saved routine, served monitor. What should the team do?

## What happened

- **Cause:** the saved predictions were made in mixed precision (`torch.autocast` in `perception/evaluate_runs.py`). The served
  system uses full precision. The melanoma probability is 0.2527 against 0.2519, and the score 35.03 against 34.95. The
  cut-off is 35.
- **Not the cause:** preprocessing (the input tensors are identical), the processor against the graphics card (0.000002 apart in
  full precision), the batch size (0.000001), chance (a repeat is identical), the package versions (two rehearsals agree).
- **Effect on results:** none on O1, O2 or O5 beyond the third decimal. The melanoma and cancer counts are the same.
- **How close others are:** if the melanoma probability moved by 0.0046, the largest difference seen, 13 of 1,503 images could
  change level. One did.

Evidence: `results/derm32_rehearsal_2026-12-24/` and `evaluation/precision_check.py`.

## Is the strict check right?

**Yes.** It found a real mismatch between how the figures were made and how the system runs. It should stay strict. Its limit on
probabilities (0.02) is far looser than needed: in full precision the largest difference is 0.000002.

## Options

| Option | For | Against |
|---|---|---|
| **A. Compare with full-precision predictions (suggested)** | Removes the cause. No exception is needed: the comparison above had 0 of 1,503 different levels. The probability limit can be tightened from 0.02 to 0.0001 | One more validation run of about 5 minutes, and a second prediction file to explain |
| B. Accept a changed level near a cut-off | No new run | Weakens the check, and hides the next real fault near a cut-off |
| C. Accept this one image by name | No new run | An exception written after seeing the result |

An earlier draft suggested option B. The cause was not known then.

## What is still missing for option A (24 Dec 2026)

- **The full-precision file does not exist, and there is no command that makes it.** `evaluation/precision_check.py` prints a
  comparison and saves no predictions. A command has to be written and reviewed first.
- **The temperature must not be fitted again.** `perception/calibration_report.py`, which writes the prediction files, fits it.
  The new file has to use the registered 1.4213.
- **The file has to come from the separate evaluation code, in full precision.** Made by the served code, it would only
  compare the system with itself.
- **The comparison above ran once,** on Kaggle with PyTorch 2.11.0, and its result was copied by hand. No member has repeated it.

## When the check may say PASS

Only after three recorded answers for A, and when all of this holds:

1. The reference is made by a committed command, and its SHA-256 and the package versions are recorded.
2. All 1,503 validation images are processed, exactly 32 are refused, and 0 of the 1,471 recommendations differ.
3. The probability limit is 0.0001.
4. A planted fault still makes the check fail.
5. A second member repeats the run.

## If the answer is A

1. Make the saved predictions again on validation with mixed precision switched off, and commit them beside the old file.
2. Point `evaluation.rehearsal --offline` at the new file, and set the limit to 0.0001.
3. Leave the temperature, the cut-offs, the rules and the published validation figures as they are. State in the report that
   the published comparisons used mixed precision and that the served counts are in the rehearsal record.
4. Rehearse again after the freeze. It has to say PASS.

| | Alfaisal | Abdelrahman | Maged |
|---|---|---|---|
| Answer (A, B or C), date | | | |
