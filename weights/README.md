# Model weights (DERM-28)

Checkpoints (`*.pt`) are not committed (see `.gitignore`). This folder holds the **ensemble specs**: which
checkpoints the app loads, their temperatures and the TTA mode. They are written from the DERM-26 selection with:

```
python -m perception.ensemble --selection results/derm26_selection/selection.json \
    --candidate "ensemble-top3|dihedral8" --weights-dir weights --out weights/ensemble-top3.json
```

| Spec | Members | Val BA at mel recall 0.80 | ECE (DERM-53) |
|---|---|---|---|
| `ensemble-top3.json` | resnet18-384, convnext-tiny-384, resnet18-baseline | 0.806 | 0.021 |
| `ensemble-all.json` | all seven DERM-14/18/26 checkpoints | 0.823 | 0.023 |
| `single-convnext-small-288-none.json` | convnext-small-288, no TTA | 0.797 | 0.016 |
| `single-convnext-small-288-flip4.json` | convnext-small-288, 4-view TTA | 0.804 | 0.024 |
| `single-resnet18-baseline-none.json` | resnet18-baseline, no TTA | 0.794 | 0.031 |

Single-model specs use the model's own temperature and an ensemble temperature of 1, which gives exactly the
DERM-26 single-model maths.

CPU time per case on the demo laptop is in `results/derm28_timing/` (objective O6: under 3 s). Only the single
models without TTA meet it there; the ensembles take 6.9 s (top-3) and 19.9 s (all-7).

## Getting the checkpoints

On Kaggle, attach the private dataset **`alfaisalkhalid/dermascan-weights-v1`** (all seven `.pt` files plus
`SHA256SUMS.txt`; ask Alfaisal to add you as a collaborator); it mounts at `/kaggle/input/dermascan-weights-v1/`.
Locally, copy the `.pt` files (or unzip the two bundles Alfaisal shares) into this folder and check them:

```
sha256sum -c SHA256SUMS.txt        # Windows PowerShell: Get-FileHash <file> -Algorithm SHA256
```

- `dermascan-weights-top3.zip` (191 MB): the three top-3 members
- `dermascan-weights-other4.zip` (351 MB): the other four, needed only for `ensemble-all`

They were trained on Kaggle (notebooks DERM-14, DERM-18 and DERM-26 "P100") with seed 42. HAM10000 is
CC BY-NC 4.0, so these weights are for non-commercial use only.

The served system also needs the out-of-scope gate, `ood-resnet18-baseline.npz` (in the dataset since version 3,
21 Dec 2026). `README.md` in the repository root has the complete start-up steps for the served system.

## Running the app with the ensemble

```
DERMASCAN_ENSEMBLE=weights/ensemble-top3.json uvicorn app.main:app
```

(PowerShell: `$env:DERMASCAN_ENSEMBLE="weights/ensemble-top3.json"; uvicorn app.main:app`)

## Release integrity (QR5)

- **Served checkpoint.** `resnet18-baseline.pt` has SHA-256
  `1eb132e5ba4ac684f292f314424b2552b4b3b5add0fff1b4d3261da70fb70ace` (`SHA256SUMS.txt`). The value was taken from the
  checksum file in the private Kaggle dataset `alfaisalkhalid/dermascan-weights-v1`, version 1, which holds all seven
  checkpoints.
- **Checked at start-up.** `single-resnet18-baseline-none.json` records this hash for its member. `load_spec` checks
  it at start-up, and a different file stops the server. This holds when the app is started from the release spec
  (`DERMASCAN_ENSEMBLE`), which is the only documented way to run the demo. The development route
  `DERMASCAN_CHECKPOINT` does not check the hash.
- **The gate is checked too.** The spec records `ood_sha256`. A missing, changed, damaged or mismatched gate file stops the
  server. The spec is marked `"release": true`, so it is also refused when the gate or a hash is removed from it.
- **Reproducibility.** It is at the level of the metrics, not the bytes. Retraining with seed 42 reproduced every
  DERM-26 metric to 3 decimals (7 Dec), but GPU training is not bit-for-bit deterministic, so a retrained file has a
  different hash. The hash identifies the evaluated weights. The training notebooks and `experiments/log.csv`
  reproduce how they were made.
