# Decisions the team has to make before the 3 January freeze

**Status: PROPOSED, 24 Dec 2026.** Nothing on this page is decided. Each row needs a clear yes or no from all three members
(Ground rule 5). Write your name and the date yourself. A pull-request approval counts only for what that pull request does.

| # | Question | Suggested answer | Why | If yes, what changes | Alfaisal | Abdelrahman | Maged |
|---|---|---|---|---|---|---|---|
| 1 | FR4: how is the out-of-scope check reported? | **Not met** (54.2% against 95%) | The target is one figure and it was missed | Design report, model card, final report (`docs/model_card.md` is ready) | | | |
| 2 | Keep the gate's cut-off, or register a stricter one? | **Keep it** | It was fixed in advance. A stricter one refuses more real images and needs a new validation run | Nothing. The limitation is stated | | | |
| 3 | Which model is frozen? | **ResNet-18**, with the calibration comparison disclosed | A change restarts the gate, the rules, the timing and the card with ten days left | Sign `docs/decisions/served-model.md`, section 9 | | | |
| 4 | Sign off the active rules `fuzzy-v0.2`? | **Yes** | In use since 20 Dec; Maged's agreement is not recorded | Sign `docs/decisions/derm27-option-b.md` (pull request #44) | | | |
| 5 | Approve the test protocol with its proposed changes? | **Yes, after reading it** | The test runs once; the old scripts could have wasted it | `docs/test-protocol.md` goes from DRAFT to APPROVED (pull request #39). **This does not approve the test run** | | | |
| 6 | Blank age or body site: what does the screen do? | **Warn, as in #41** | 88 of 1,503 results are less urgent without them. Requiring them would block cases where they are unknown | Nothing more. The alternative is to treat a blank age as older: more melanomas urgent, but benign urgent rises to about 30% (exploratory) | | | |
| 7 | Stop pre-selecting the recommendation? | **Yes** | One click should not be able to record agreement | Draft pull request #42; one line in the design report | | | |
| 8 | Contracts: new error cases (v1.3) and logging of model failures (v1.4)? | **Yes to both** | A failure leaves no trace today | #41 (v1.3) and draft #43 (v1.4) | | | |
| 9 | A confident akiec result (actinic keratosis or Bowen's disease): routine or urgent? | **Routine, as now** | HAM10000 mixes the two, and a change needs re-tuning | Close the question in `docs/fuzzy-design.md`, section 7 | | | |
| 10 | The rehearsal's strict check: one benign image of 1,471 changed level. The saved predictions were made in mixed precision, the served system uses full precision | **Keep the check strict and compare with full-precision predictions** (option A in `docs/decisions/rehearsal-reference.md`, #39) | It removes the cause instead of allowing an exception. In full precision no level differed | One validation run of about 5 minutes, a new reference file, a tighter limit in `evaluation/rehearsal.py` | | | |
| 11 | O2 on cancers referred (93.8% against 95%): how is it reported? | **Not met**, with the trade-off stated. Keep the rules | A larger move of the rules reaches 168/176 (95.5%) on validation, but benign referrals rise from 31.5% to 37.9%, and on held-out halves the average stays at 94.5% (`results/derm30_referral_tradeoff/`) | Final report, model card. The alternative is to register a new move before the freeze | | | |
| 12 | The model files stay private and lecturer access is not requested (project lead, 20 Dec). Do all three agree, and what does the assessor get instead? | **Yes. The assessor sees the real model in the live demo, and the release gives the two hashes** | The licence question is open, so the files are not public. Without access the assessor cannot run the real model, so the report has to say so | `docs/decisions/qr5-weights.md`, design report QR5, release notes. Alfaisal owns the Kaggle data set | | | |
| 13 | Freeze and timing procedure | **Yes, as drafted** | Tag, rehearse, time on the laptop, approve, test once | `docs/release/freeze-procedure.md` (#48) | | | |
| 14 | Usability study: approve the protocol and the pack? | **After the contact details are filled in** | The task sheet and the case list now agree | `docs/usability/`; recruitment can start | | | |

**Not a decision of the team:** when and how the design report is submitted depends on the lecturer. It is not submitted.

**Not part of this page:** permission to open the sealed test set. That needs its own written approval, after the freeze.
