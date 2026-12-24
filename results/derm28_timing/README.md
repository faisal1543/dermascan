# DERM-28 / O6: CPU time per case on the demo laptop

**Correction, 24 Dec 2026: O6 is not measured, and nothing here shows that it is met.** O6 asks for the 95th percentile over 50
validation images through the whole server (`docs/o6-timing.md`). The figures below are medians of repeated runs on one
picture, without the server, and before the out-of-scope gate was fitted. They compare the candidates. Earlier versions of
this page said that some candidates "meet O6".

Measured on 17 Dec 2026 on the demo laptop (Alfaisal's): Intel Core i7-13620H (6 performance + 4 efficiency
cores, 16 logical CPUs), Windows, Balanced power plan, Python 3.10, PyTorch 2.7.1 CPU build, no GPU used.
Other desktop apps were open, as they would be in a demo.

```
python scripts/time_ensemble.py --spec weights/ensemble-top3.json --runs 20 --threads 6 --out results/derm28_timing/<name>.json
```

The script times exactly what the API runs per image (`EnsemblePredictor.c1`): decode, transforms, every TTA view
through every member, the ensemble maths and the Grad-CAM heatmap. Input: a 600 × 450 JPEG (HAM10000 size).
Each figure is the median of 10–20 runs after 2 warm-up runs. The model load (one-off, at server start) is
not included.

## Result

The limit used for the comparison: a median under 3 s per case.

| Candidate (spec in `weights/`) | Val BA at mel recall 0.80 | Mel precision | ECE | Median s / case | p90 | Median under 3 s |
|---|---|---|---|---|---|---|
| ensemble-all, dihedral8 (`ensemble-all.json`) | 0.823 | 0.545 | 0.023 | 19.9 (10 threads) | 22.3 | no |
| ensemble-top3, dihedral8 (`ensemble-top3.json`) | 0.806 | 0.477 | 0.021 | **6.9** (6 threads) | 8.1 | no |
| convnext-small-288, flip4 (`single-convnext-small-288-flip4.json`) | 0.804 | 0.480 | 0.024 | 4.06 (6 threads) | 4.53 | no |
| **convnext-small-288, no TTA** (`single-convnext-small-288-none.json`) | **0.797** | 0.477 | 0.016 | **1.95** → **1.06** after #22 (6 threads) | 2.16 → 1.23 | **yes** |
| resnet18-baseline, no TTA (`single-resnet18-baseline-none.json`) | 0.794 | 0.422 | 0.031 | 0.39 (6 threads) | 0.45 | yes |

**Update 18 Dec, after PR #22** (single-model specs without TTA now run one forward pass; the out-of-scope gate is not
fitted yet, and its sharpness and Mahalanobis steps add only a few milliseconds): ConvNeXt-Small 288 without TTA **1.06 s** (p90 1.23 s), ResNet-18 baseline 0.21 s,
ConvNeXt-Small flip4 3.65 s (`demo-laptop-singles-t6-onepass.json`). Same laptop, 6 threads, 20 runs.

Top-3 at 10 threads (PyTorch's default here) took 9.3 s, and at 4 threads 7.4 s. Six threads, one per
performance core, was the fastest setting. Validation numbers are from `results/derm26_selection/selection.json`
and `results/derm53_calibration/`.

## Reading

- **Neither ensemble can meet O6 on this laptop.** Top-3 is more than twice the limit even with the best thread
  setting, and all-7 is almost seven times over. Each case runs 8 TTA views through every member, plus a Grad-CAM
  backward pass.
- **DERM-26's Kaggle CPU estimates were optimistic by 2.6–5×.** For example, top-3 was estimated at 2.64 s and
  measured 6.9 s, and ConvNeXt-Small without TTA was estimated at 0.36 s and measured 1.95 s. The estimate timed
  one forward pass plus the live overhead (decode, transforms, Grad-CAM) on Kaggle's Linux CPU and multiplied the
  forward by the number of views. On this laptop a Windows build, hybrid performance/efficiency cores, a laptop power
  plan and open apps all cost time. Measured times on the demo machine are the ones that count for O6.
- **The candidates with a median under 3 s are the single models without TTA.** ConvNeXt-Small 288 scores BA 0.797 at
  1.95 s, with the best calibration of all (ECE 0.016). It is 0.003 under the team's 0.80 goal and 0.009 under
  top-3. DERM-26 found no statistically clear gain for any candidate over the ResNet-18 baseline (+0.029 for the
  best, 95% CI −0.013 to +0.064), so these differences are within validation noise. Melanoma precision is the
  same as top-3 (0.477 vs 0.477).

## Revised recommendation (18 Dec): ResNet-18 baseline, unless the gaming laptop runs top-3 under 3 s

Two checks made after the first version of this README change the pick:

1. **Our pre-registered rule** (DERM-26: near-ties within 0.01 BA go to the faster candidate on CPU), applied to
   the candidates with a median under 3 s on this laptop: ConvNeXt-Small no-TTA (0.797) and ResNet-18 no-TTA (0.794) are
   a near-tie, so the rule picks **ResNet-18** (0.21 s per case).
2. **Triage safety (O2) with the current rules** (`reasoning/rules`, fuzzy v0.1, tuned on ResNet-18 outputs),
   using the calibrated validation CSVs from DERM-53:

These are image counts under the retired rules. The O2 targets (85% and 95%) apply to lesions, so the table does not show
whether O2 is met.

| Served model | Melanoma images urgent | Malignant images urgent or routine | Benign images urgent |
|---|---|---|---|
| ResNet-18 baseline, no TTA | 84.3% | 95.9% | 16.0% |
| ensemble-top3 | 83.1% | 94.9% | 10.9% |
| ensemble-all | 75.3% | 90.1% | 7.4% |
| ConvNeXt-Small 288, no TTA | **65.1%** (34 melanomas to "monitor") | 85.3% | 6.0% |

ConvNeXt-Small's calibrated probabilities are spread differently, so the rules tuned on ResNet-18 send far
fewer melanomas to urgent. Serving it would need DERM-27 to re-tune the rules first.

**So:** serve the ResNet-18 baseline on CPU. On validation it reaches the O1 targets and the top-class calibration target of O5.
Its median on one picture is under 3 s; O6 is not measured. By lesion, O2 is not met (`docs/model_card.md`). If the gaming laptop runs ensemble-top3 under 3 s per case (BA 0.806, the team's 0.80
goal), that is the alternative, with O6 measured on that machine. Whichever model is chosen, DERM-27 tunes the
rules on that model's calibrated CSV (`results/derm53_calibration/`), and the OOD gate is fitted for it.

## Decision needed (team meeting)

The proposal fixes O6 at under 3 s on CPU, so the served model has to change from the pre-registered winner.
Options:

1. Serve ConvNeXt-Small 288 without TTA: reaches the O1 and O5 targets on validation, with a median under 3 s on one picture
   (O6 is not measured), but the current rules miss O2 badly with it
   (see above). Superseded by the revised recommendation.
2. Serve ensemble-top3 and report O6 as not met (6.9 s), or meet it only on a GPU machine.
3. Speed up top-3 (fewer TTA views, a cheaper Grad-CAM member, ONNX Runtime). Each changes the scored maths and
   would need re-validation, so it is not something to do days before the design report.

The app already serves any spec here: `DERMASCAN_ENSEMBLE=weights/single-convnext-small-288-none.json`.
For DERM-27, the matching calibrated validation CSV is
`results/derm53_calibration/val_predictions_convnext-small-288-none.csv`.

## Other machines

O6 is written as CPU time, so the demo-laptop CPU numbers above are the ones that test it. If the team demos on a
stronger machine, time it the same way before deciding (and say in the report which machine O6 was measured on):

```
python scripts/time_ensemble.py --spec weights/ensemble-top3.json --spec weights/ensemble-all.json \
    --spec weights/single-convnext-small-288-none.json --runs 20 --threads 6 --out results/derm28_timing/<machine>.json
```

Add `--device cuda` (NVIDIA gaming laptop, CUDA build of PyTorch) or `--device mps` (Apple-silicon MacBook) to see
the GPU time as well. GPU numbers answer "how fast can the demo be", not O6 as written.

## Files

`demo-laptop.json` (top-3 and all-7, default threads), `demo-laptop-top3-t6.json`, `demo-laptop-top3-t4.json`,
`demo-laptop-singles-t6.json`, `demo-laptop-singles-t6-onepass.json` (after #22).
