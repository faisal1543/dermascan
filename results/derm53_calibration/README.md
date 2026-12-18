# DERM-53: temperature scaling and calibration error (validation, objective O5)

Owner: Alfaisal. Run on 17 Dec 2026 with

```
python -m perception.calibration_report --inputs results/derm26_selection/eval/*.npz \
    --metadata results/derm14_resnet18_baseline/val_predictions.csv --out results/derm53_calibration
```

on the seven DERM-26 eval files (`results/derm26_selection/eval/*.npz`, copied from `runs/eval/` of the Kaggle notebook "DERM-26 model selection P100",
dihedral8 TTA logits). It takes 2 seconds on a laptop CPU and needs numpy, pandas and matplotlib only.
**Validation only (1,503 images, 1,122 lesions). The test split was not read.**

The temperatures are the ones DERM-26 fitted and `weights/ensemble-*.json` serves. This run reproduces every
temperature and the after-scaling ECE in `results/derm26_selection/selection.json` exactly. The fitting method
is described in `perception/calibration.py` and `perception/select_model.py`: one temperature per member, then
one on the ensemble, all by validation NLL. Temperature scaling never changes the top class, so balanced
accuracy and recall are unchanged (checked: `argmax_unchanged` is true for both candidates).

## Result

Top-label ECE, 15 equal-width bins. O5 target: ≤ 0.10.

| Candidate | ECE before (all T = 1) | ECE after (served) | 95% CI, after (lesion bootstrap) | After, cross-fitted | Ensemble T |
|---|---|---|---|---|---|
| ensemble-all (7 models) | 0.039 | **0.023** | 0.019 to 0.042 | 0.024 | 0.62 |
| ensemble-top3 | 0.019 | **0.021** | 0.019 to 0.042 | 0.018 | 0.75 |
| convnext-small-288, no TTA | 0.089 | **0.016** | 0.015 to 0.040 | 0.022 | (single model, T 2.28) |
| resnet18-baseline, no TTA | 0.076 | **0.031** | 0.025 to 0.056 | 0.032 | (single model, T 1.42) |

The two single models are included because they are the candidates that meet O6 (under 3 s) on the demo
laptop. The ensembles do not (DERM-28, `results/derm28_timing/`).

Members (dihedral8 TTA), ECE before → after:

| Member | T | Before | After |
|---|---|---|---|
| convnext-small-288 | 1.99 | 0.065 | 0.023 |
| convnext-tiny | 1.81 | 0.091 | 0.023 |
| convnext-tiny-384 | 1.53 | 0.059 | 0.018 |
| effnet-b0 | 1.50 | 0.070 | 0.022 |
| effnet-b3-300 | 1.64 | 0.050 | 0.022 |
| resnet18-384 | 1.29 | 0.047 | 0.021 |
| resnet18-baseline | 1.29 | 0.054 | 0.028 |

![Reliability before and after temperature scaling](reliability.png)

## Reading

- **O5 calibration is met on validation for every candidate, with margin:** ECE 0.016–0.031, and even the upper
  end of the widest 95% CI (0.056) is well under 0.10. The cross-fitted ECE (temperatures fitted on half of the lesions
  and scored on the other half, both ways) is the same size. Fitting and scoring on the same images therefore
  did not flatter the result.
- **Every single model is over-confident** (all T > 1) and temperature scaling cuts its ECE by 55–75%.
- **The ensembles behave differently.** Averaging several over-confident models gives a slightly
  *under*-confident ensemble, so the ensemble temperature is below 1 (it sharpens). For top-3 the raw average happens
  to have a low ECE already (0.019). The fitted temperatures minimise NLL rather than ECE, so after scaling it is
  0.021. That is within noise (the CIs overlap almost completely). The served pipeline still uses the fitted
  temperatures, because NLL is what the fuzzy layer's probability inputs depend on.
- **This is not the final O5 claim.** The sealed test run (DERM-32) reports ECE once with these temperatures
  fixed, together with the subgroup gap (≤ 5 points) and the model card, which O5 also requires.

## Files

- `calibration.json`: every number above, plus the reliability-bin counts before and after.
- `reliability.png`: reliability diagrams. Bins with fewer than 10 images are drawn hollow, because at low
  confidence they hold only a handful of images.
- `val_predictions_<candidate>.csv` (one per candidate above): **calibrated validation C1 CSVs** in
  the v1.1 offline format (`image_id,dx,age,sex,localization,p_<class>,p_malignant,entropy,model_version`),
  one row per validation image. These are the inputs for tuning the fuzzy layer (DERM-27). Use the file for the
  candidate the team serves. The O6 timing (DERM-28) leaves the two single models.
