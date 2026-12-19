# Data (not committed)

HAM10000: Tschandl, Rosendahl & Kittler (2018).

- **Copy we used.** Kaggle "Skin Cancer MNIST: HAM10000" by K Scott Mader, **version 2**,
  https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000. Its licence label is **CC BY-NC-SA 4.0**.
  Only the images and `HAM10000_metadata.csv` are used.
- **Upstream.** Harvard Dataverse https://doi.org/10.7910/DVN/DBW86T (version 4). Its Terms of Use are
  **CC BY-NC 4.0**.
- **Both declarations are honoured:** non-commercial use only, attribution, and no sharing of adapted material under
  terms incompatible with ShareAlike. Neither is treated as overriding the other; see
  `docs/decisions/licensing.md`.

- **Kaggle:** add the HAM10000 dataset to your notebook (already hosted, no download).
- **Local machine:** download once into a plain local folder such as `C:\data\HAM10000`
  — never inside OneDrive or another synced folder (syncing can corrupt images).

## Non-dermoscopic photos for the out-of-scope check (DERM-28)

Caltech 101 — Li, Andreetto, Ranzato & Perona (2022), *Caltech 101* (Version 1.0), CaltechDATA,
https://doi.org/10.22002/D1.20086, licence **CC BY 4.0**. About 9,000 everyday photos in 101 object
classes plus a background class. Used only to *report* how many non-skin photos the check refuses
(`perception/fit_ood.py`, step 5); the thresholds themselves are set on HAM10000 validation images.
At most 1,000 photos are drawn, with seed 42. Not committed; add it to the Kaggle notebook as an input.

Nothing in this folder except this README is committed (see `.gitignore`).
