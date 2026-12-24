# Splits — FROZEN on 16 Nov 2026 (DERM-10)

`splits.csv` (columns: `image_id, lesion_id, dx, split`) was created once by
`python -m perception.make_split` — StratifiedGroupKFold(20 folds, shuffle, seed 42) on
`lesion_id`, stratified by `dx`; 3 folds test, 3 folds val, 14 folds train.

| Split | Images | Lesions | Share |
|---|---:|---:|---:|
| train | 7,009 | 5,230 | 70% |
| val | 1,503 | 1,122 | 15% |
| test | 1,503 | 1,118 | 15% |

Class shares are within 0.1 percentage points of each other across the three splits.
SHA-256: `98485423d758cae1ed8b7adf64c3e92d31a6afd4d48de7a26e89355238e34b38`

**Never regenerate or edit `splits.csv`.** On `main`, `tests/test_splits.py` checks that no lesion spans two splits, that
every class is in every split, that all 10,015 images appear once, and that the file hash is unchanged.
The test split stays sealed until W8 and is run once (DERM-32).

## What the seal covers, and what the tests read (24 Dec 2026)

**Status: not resolved.** The seal stops the model from being run on the test images and scored (`evaluation/guard.py`). It does
not hide the identifiers and labels of the test rows: they are in this file, and the repository is public.

Verified by running the test suite with made-up rows in place of the test rows:

| Version | Tests that open `splits.csv` | Tests that load the identifiers and labels of test rows |
|---|---:|---:|
| `main` (`4e29c38`) | 10 | **8** |
| `main` with pull request #49 alone | 7 | **3** |
| #38 to #41 and #44 to #48 together, with #49 | 16 | 0 |

- No test opens a test image, a test prediction or a test result. None exists in the repository.
- **#49 alone does not resolve this.** The three remaining tests load the rows through `load_validation`, which #38 changes.
  Both are needed.
- **#49 removes two checks:** that every class is in every split, and that every image name is unique. The file hash still
  detects any change to the file.
- **With #49, the lesion numbers of test rows are still read,** because the check for a lesion in two splits needs them.

Unresolved: neither pull request is reviewed or merged. The team has not decided whether to keep the two removed checks as a
manual command. If #49 is merged, the first paragraph above has to change with it.
