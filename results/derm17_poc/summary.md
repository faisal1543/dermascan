# DERM-17 proof of concept: one real image end to end

Kaggle notebook "DERM-17 PoC end to end", version 1, 6 Dec 2026, CPU (no accelerator), 124.8 s run.
Code: branch `feature/DERM-17-poc-real-cnn` at commit e2751f3. Checkpoint: DERM-14 `best.pt` (ResNet-18, validation epoch 12).

- Image: `ISIC_0024315` (validation split; true label `mel`; age 55; site trunk)
- Model: `cnn-resnet18-v1` · Rules: `fuzzy-v0.1-draft` · API round trip 0.92 s (CPU, includes Grad-CAM)
- CNN top class: `mel` (0.979); p_malignant 0.979; entropy 0.054
- Fuzzy recommendation: **urgent** (score 84.5); rules fired: F2 (floor: strong melanoma evidence is always urgent), R1
- Clinician decision recorded through `/api/cases/{id}/decision`: `urgent` (case log row written; image stored only as its SHA-256)
- Contract checks passed: 9/9 (C3 response keys; C1 class order; probs sum to 1; p_malignant; entropy in 0-1;
  real CNN not the mock; Grad-CAM heatmap present; C2 urgency; C2 fired rules listed)
- Review screen: driven in headless Chromium (Playwright) through the real uvicorn server; it shows
  "Urgent", score 84.5 of 100 and both rule explanations, with the decision form ready.

Evidence files (in the Kaggle notebook's output, `derm17_poc/`): `response.json`, `heatmap.png`,
`screen_result.png` (153.65 kB), `summary.md`. The case-log database is not exported.

Not yet in the live path (DERM-28): the Mahalanobis out-of-distribution check (`ood_score` is null).
The old checkpoint has no stored temperature, so T = 1 here; new runs store one (perception/calibration.py).
