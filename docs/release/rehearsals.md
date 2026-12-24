# Rehearsals, questions and backup video

**Status: DRAFT, 24 Dec 2026. No rehearsal has taken place.** Fill in the table only after each one.

| | Date | Present | Time taken | Demo worked? | What to change |
|---|---|---|---|---|---|
| Rehearsal 1 | | | | | |
| Rehearsal 2 | | | | | |
| Question drill | | | | | |

## Questions to expect. Every member should be able to answer each one

1. Why do you not use the most accurate model? (ResNet-18 follows the rule written before the results. ConvNeXt-Small has better
   probabilities. We say so. `docs/decisions/served-model.md`, section 9)
2. Is your melanoma percentage right? (No, too high on average: melanoma ECE 0.098)
3. What does the fuzzy layer add over a simple threshold? (Reasons a doctor can read. On validation it sent 5.3 points fewer benign
   images urgent, but the interval, 12.0 fewer to 2.9 more, includes no difference)
4. Which objectives did you miss? (O2 on validation, FR4)
5. What happens if I leave the age out? (The result can be less urgent: 88 of 1,503. The screen warns)
6. Does it work on dark skin? (Not known. The data does not record skin tone)
7. How do you know that you did not tune on the test set? (Lesion-grouped split frozen on 16 November, a guard in the code, one
   approved run)
8. What did AI tools do, and how did you check it? (`docs/ai-use-log.md`; each member answers for their own rows)
9. What is stored about a patient? (A hash of the image, age, site, result, decision, reason, reviewer ID)
10. Show me the line of code that stops a doctor from skipping the reason. (`app/caselog.py`, `decide`)

## Backup video

- **When:** after the feature freeze (11 Jan), with the version that will be tagged. The existing 1:44 video was made for the
  design phase and shows an older version.
- **What:** the four demo cases in one take, 1280 × 720 or larger, at most 3 minutes, with `/health` visible at the start.
- **Do not show:** names, e-mail, other windows, a participant's data.
- **Who watches it before it is used:** a member who did not record it. Check: right version, readable text, sound, "not met" said for FR4.
- **Where:** on the laptop and a USB stick, and one shared link. Test the link from an account that does not own it.
