# Freeze and test procedure

**Status: PROPOSED, 24 Dec 2026.** Dates are from the project plan. `docs/test-protocol.md` is the authority for the test
itself; this page only gives the order.

| Step | Who | By | Done when |
|---|---|---|---|
| 1. Review and merge the recovery pull requests, in the order below | Reviewers named in each | 30 Dec | All merged by people, CI green on `main` |
| 2. Settle the open decisions (`docs/decisions/open-decisions-2026-12-24.md`) | All three | 30 Dec | Every row has three names and dates |
| 3. Reinstall on the demo laptop, start the real system, run the clean-install check | Maged | 31 Dec | `clean-install-check.md` filled in |
| 4. Approve `docs/test-protocol.md` | All three | 2 Jan | Status line changed from DRAFT to APPROVED by a person |
| 5. **Freeze:** tag `v0.9-freeze` on `main` | Alfaisal | 3 Jan | Tag pushed. After this, no model, rule, gate, threshold or evaluation code changes |
| 6. Rehearse on validation with the frozen code (a trial on 24 Dec worked; `results/derm32_rehearsal_2026-12-24/`, #39) | Alfaisal | 4 Jan | `evaluation.rehearsal` says PASS, after the team has settled decision 10 |
| 7. Measure O6 on the demo laptop (`docs/o6-timing.md`) | Laptop owner | 9 Jan | `results/o6/demo-laptop.json` committed. Report the 95th percentile |
| 8. **Approve the test run, in writing** | Project lead, after the team agrees | after 6 | `results/test_run/APPROVAL.json` written by that person. Never by a script or an assistant |
| 9. Run the test once and score it once | Alfaisal | 10 Jan | Every figure published, good or bad |
| 10. Feature freeze | All | 11 Jan | Bug fixes only |

**Stop points.** Do not go on to step 5 with an open decision in rows 1 to 5 or 10 of the decision sheet, to step 8 without a
PASS in step 6, or to step 9 without the file from step 8. If the test run fails half-way, stop and follow the protocol;
do not run it again.

## Order for merging

| Order | Pull request | Why here |
|---|---|---|
| 1 | #38 baseline comparison | #39 builds on it. Until it is merged, nobody merges anything into its branch |
| 2 | #39 safe test run | **Point it at `main` first**, run its checks again, then ask for the review. Until then the review rule does not cover it |
| 3 | #49 tests that do not load sealed image names or labels, if the team wants it | Draft. Takes full effect only together with #38, and removes two checks (`splits/README.md`) |
| 4 | #40 served path | |
| 5 | #41 screen and uploads | **Needs a yes from all three:** contract v1.3 |
| 6 | #44 DERM-27 evidence, #45 rule wording, #46 packages | Any order. `docs/CHANGELOG.md` can conflict: keep every row |
| 7 | #47 documents | **Needs a yes from all three:** it edits the contract text and ground rule 9 |
| 8 | #48, this one | |
| 9 | #42 and #43, only if all three say yes | Drafts. Point them at `main` after #41 is merged |

**State on 24 Dec 2026:** all are open, none has a review, and none of the decisions above has been taken.

All of #38 to #41 and #44 to #48 were merged together on the branch `integration/recovery-check` and passed the full test suite
in a local run on 24 Dec 2026 (commit `f8c4d6c`: 419 passed, 1 skipped because it needs the HAM10000 images; PyTorch and browser
tests included). Six tests were left out there because they read sealed rows of the split file: the five in `test_splits.py` and
`test_refuses_test_rows`. They run in the GitHub checks of each pull request. That branch is for checking only. Do not merge it.
