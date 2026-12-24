# Demo script: 10 minutes, then 5 minutes of questions

**Status: DRAFT, 24 Dec 2026.** Speakers are a suggestion. Figures marked [test] come after the test run; until then say
"on validation". Do not use the image `ISIC_0024315` for the audience if it was used in the usability sessions.

| Time | Who | Say | Show |
|---|---|---|---|
| 0:00 | Alfaisal | A GP sees a mole. Refer today, later, or watch it? Our prototype suggests an answer, explains it, and leaves the decision to the doctor | Title, problem |
| 1:15 | Abdelrahman | Three parts: a network reads the image, fuzzy rules turn uncertain evidence into urgency, the doctor decides | Architecture |
| 2:30 | Maged | **Live, case 1: clear melanoma.** Type the reviewer ID, choose the image, age and site. Point at urgent, the reasons and the heatmap. Confirm | Screen |
| 4:00 | Maged | **Case 2: the same kind of case with the age left blank.** Point at the warning | Screen |
| 4:45 | Maged | **Case 3: disagree.** Choose another level; the system asks for a reason; the log keeps it | Screen |
| 5:30 | Maged | **Case 4: a photo of an aeroplane.** Refused, with a reason. Say at once: "It refuses only about half of such photos. Our target was 95%, so this requirement is not met" | Screen |
| 6:15 | Alfaisal | Results against the targets, with intervals. Say which were missed | Results table [test] |
| 8:00 | Abdelrahman | What the rules add, honestly: readable reasons, and almost the same decisions as three plain cut-offs | Comparison |
| 9:00 | Alfaisal | Limits: one data set, no skin-tone data, no patients. What we would do next | Limits |

## Before going on stage

- [ ] Laptop plugged in, best-performance mode, network off, other programs closed
- [ ] Server started with `DERMASCAN_REQUIRE_MODEL=1`; `/health` shows `cnn-resnet18-baseline-none-v1`
- [ ] The four images in one folder, named `1` to `4`; each was tried today and gives the expected result
- [ ] New, empty case log (`DERMASCAN_DB` set to a new file)
- [ ] Video open in another window, paused at the start

## If something breaks

1. Reload the page once. 2. Restart the server once (keep the commands in a text file). 3. After 30 seconds, play the video and
keep talking. Do not show the version with made-up results as if it were real.
