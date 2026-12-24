# Dependency review, 24 December 2026 (audit N14)

Source: the advisory list PyPI publishes for each pinned version, read on 24 Dec 2026. Counts are distinct advisories.

| Package | Was | Now | Open advisories before → after | Why |
|---|---|---|---|---|
| fastapi | 0.115.6 | 0.162.5 | 0 → 0 | Needed for the newer Starlette. Newest version that supports Python 3.10 |
| starlette | 0.41.3 (not pinned) | 1.7.0 (pinned) | 7 → 0 | Parses every request and serves the review screen |
| python-multipart | 0.0.20 | 0.0.32 | 6 → 0 | Parses every upload |
| pillow | 11.0.0 | **unchanged** | 56 | See below |
| torch, torchvision | 2.7.1, 0.22.1 | **unchanged** | 9 | See below |
| pytest | 8.3.4 | unchanged | 1 | Development only: shared temporary folders on Unix |

**Pillow stays, for now.** It decodes and resizes every image, so another version can change pixel values, and with them
the probabilities the thresholds were set on. Most of its advisories are about formats and functions the app cannot reach
once uploads are limited to the JPEG and PNG decoders (PR #41). A few concern PNG or JPEG files and could slow the server
down or use much memory; the 10 MB and 50 million pixel limits reduce that, and the server listens on the laptop only.
To upgrade: install the new version, repeat the validation run (`evaluation.predict --split val`), and compare with
`evaluation.rehearsal` (PR #39). Do it only if the predictions stay the same, and only before the freeze.

**PyTorch stays.** Its advisories are about functions this app does not call, or about loading an untrusted model file. DermaScan
loads only files whose SHA-256 matches `weights/SHA256SUMS.txt`.

**How this was checked.** The full test suite passes with the new web packages on `main` (252 tests) and together with the
review-screen branch, browser tests included (298 tests). The real model on the demo laptop has not been run with them:
reinstall with `pip install -r requirements.txt` there and repeat the start-up check before the freeze.
