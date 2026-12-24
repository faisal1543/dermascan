# O6 latency measurement on the demo laptop (R13, DERM-51)

**Criterion (design report QR1).** The 95th percentile is under 3 s per case, over 50 validation images, on the
demo laptop's CPU. One case is a full `POST /api/assess`: upload, decode, out-of-scope check, CNN, Grad-CAM, fuzzy
layer and the log write.

**What counts.** Only a run on the demo laptop (Intel Core i7-13620H) with the served model's spec, the fitted OOD
gate and the release code. Earlier figures (0.21 s per case for ResNet-18, `results/derm28_timing/`) timed C1 on
one repeated image. They are evidence, not the O6 result. Timings from Kaggle or the CI machine are never reported
as O6.

## Steps on the laptop (about 5 minutes)

1. Plug the laptop in, set Windows power mode to **Best performance**, and close other applications.
2. In `C:\Users\faisa\Documents\DermaScan`: `git pull`, then check out the release branch or tag being measured.
3. Put the weights and the spec in `weights\`, check the SHA-256 sums, and make sure the spec includes the fitted
   `ood` file.
4. Run in **PowerShell**:

   ```
   $env:DERMASCAN_ENSEMBLE="weights\single-resnet18-baseline-none.json"
   $env:DERMASCAN_THREADS="6"
   $env:DERMASCAN_REQUIRE_MODEL="1"
   python scripts\time_o6.py --images <image folder 1> <image folder 2> --out results\o6\demo-laptop.json --note "plugged in, best performance, apps closed"
   ```

   In Command Prompt instead, use `set DERMASCAN_ENSEMBLE=...` and `set DERMASCAN_THREADS=6`. In PowerShell, `set`
   silently does nothing, and the script then refuses to run on mock perception.

   The script stops if results are made up or if the gate is not active. It never reports a pass for fewer than 50 images.
   **The number to report is `p95_s`** (the 95th percentile), not the median.

5. Commit `results/o6/demo-laptop.json` on a branch, or send it to Alfaisal.

## What the result file records

- **Results.** Median, p90, p95, maximum and mean over the 50 images, plus each raw time, the cold start (app
  creation and model load) and three warm-up requests. The warm-up uses the first 3 of the 50 images, so those are
  sent twice. Nothing is cached between requests, and the warm-up times are reported separately, never in the 50.
- **Machine.** OS, processor, logical CPUs, Python, torch version and threads (set by `DERMASCAN_THREADS`; 6 was fastest on this laptop), and whether CUDA is available. It
  should be false: O6 is a CPU criterion.
- **Provenance.** Git commit, spec SHA-256, the image list's SHA-256, and your note on power settings.

`meets_criterion` is true only for exactly 50 images with p95 under 3 s. The script refuses to run on mock
perception.
