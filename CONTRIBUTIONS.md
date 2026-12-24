# Contribution log

Update weekly. Link to commits, issues, pull-request reviews, tests, documents or presentation work.

## Week of 2026-11-16

| Member | What I did | Evidence (links) |
|---|---|---|
| Alfaisal Khalid Abdulaziz Ahmed | | |
| Abdelrahman Zakaria Mohamed | DERM-9: fuzzy variables and 10 candidate rules with NICE NG12 sources (`docs/fuzzy-design.md`). DERM-11: contracts C1–C4 v1 and architecture sketch (`docs/contracts.md`, `docs/architecture.md`). DERM-12 + DERM-52: Mamdani fuzzy engine (`reasoning/fuzzy.py`), versioned rule file with a source on every rule, 10 fake cases, safety tests. DERM-46: reviewed PR #3. Reviewed #6 (ran the fuzzy layer on the DERM-14 validation outputs), #8, #9 and #10. | PRs #4, #5, #7; reviews on #3, #6, #8, #9, #10; Jira DERM-9, DERM-11, DERM-12, DERM-46, DERM-52 |
| Maged Abdulsalam Al-Shami | Accepted repo invite. DERM-13: FastAPI skeleton (`/health`, `/api/assess`), input checks and error shape per C3, mocked perception wired to the fuzzy layer, tests. DERM-16: SQLite case log (C4), decision and case endpoints, review screen. | Jira DERM-13, DERM-16, DERM-47; branches `feature/DERM-13-api-skeleton`, `feature/DERM-16-review-screen` |

## Week of 2026-12-14

| Member | What I did | Evidence (links) |
|---|---|---|
| Alfaisal Khalid Abdulaziz Ahmed | Reviewed and merged #17 (DERM-15) and #18 (contracts v1.1). DERM-53: calibration report for the served ensembles (ECE before/after, lesion bootstrap CI, cross-fitted ECE, reliability plot) and the calibrated validation C1 CSVs for DERM-27. DERM-28: ensemble specs, weights bundled from Kaggle with SHA-256 sums, CPU timing on the demo laptop (O6). DERM-22: Derm Foundation linear-probe script, tests and Kaggle notebook. | Branches `feature/DERM-53-calibration`, `feature/DERM-28-weights-timing`, `feature/DERM-22-derm-foundation`; Jira DERM-53, DERM-28, DERM-22 |
| Abdelrahman Zakaria Mohamed | DERM-15: fuzzy layer v1 against the argmax and threshold baselines on validation (`reasoning/compare_baselines.py`, `results/derm15_fuzzy_v1/`); the engine reads the perception CSV and reports the uncertainty term. Contracts v1.1 edits agreed in review. DERM-20: requirements, acceptance criteria, architecture and method rationale in the design report. | Branches `feature/DERM-15-fuzzy-vs-baselines`, `docs/DERM-11-contracts-v1.1`; Jira DERM-15, DERM-20 |
| Maged Abdulsalam Al-Shami | DERM-28 (app part): out-of-scope check before any label (sharpness + Mahalanobis on CNN features, `perception/ood.py`; thresholds pre-registered in `perception/fit_ood.py`), EXIF-aware decoding, single forward pass for one-model specs, heatmap beside the image and plain-language cannot-assess reasons on the screen, plain `def` endpoint, fail-fast on a bad checkpoint. DERM-21: design report sections on interface design (with screen mock-ups), deployment plan and security/privacy controls (`docs/design/`). Reviewed and approved #19 (calibration), #20 (O6 timing) and #21 (Derm Foundation). | Branch `feature/DERM-28-ood-and-screen`; reviews on #19, #20, #21; Jira DERM-21, DERM-28 |

## Weeks with no entry yet: drafted from GitHub on 24 Dec 2026, **to be checked and completed by each member**

This is only what GitHub shows: who opened each merged pull request and who reviewed it. It does not cover meetings,
writing, Kaggle runs or presentation work. Correct it, add what is missing, then move each row to its week.

| Week of | Member | Pull requests opened and merged | Reviews on others' work (approved) | Checked by the member |
|---|---|---|---|---|
| 2026-11-16 | Alfaisal | #3 (review fixes), #6 (ResNet-18 baseline). #1 and #2 were merged on 15 Nov | #4, #5, #7 to #10 | [ ] |
| 2026-11-23 | Maged | #12 (merged 25 Nov; opened the week before) | | [ ] |
| 2026-11-23 | Alfaisal | | #12 | [ ] |
| 2026-11-30 | Alfaisal | #13, #14 (opened and merged 6 Dec); #15, #16 (opened 6 Dec) | | [ ] |
| 2026-11-30 | Maged | | #13, #14 | [ ] |
| 2026-12-07 | Alfaisal | #15, #16 (merged 7 Dec) | | [ ] |
| 2026-12-07 | Maged | | #15, #16 | [ ] |
| 2026-12-14 | Alfaisal | #19 to #21, #23 to #34, #36 | #17, #18, #22, #37 | [ ] |
| 2026-12-14 | Abdelrahman | #17, #18 | #23 to #27, #31, #32 | [ ] |
| 2026-12-14 | Maged | #22, #37 | #19 to #21, #27 to #30, #32 to #34, #36 | [ ] |
| 2026-12-21 | all | Recovery work of 24 Dec: pull requests #38 to #46 and later, prepared with Claude and opened from the `faisal1543` account. Not reviewed or merged yet | | [ ] |
