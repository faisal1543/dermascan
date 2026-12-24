# User guide

**Status: DRAFT, 24 Dec 2026**, for the screen in pull request #41. To be checked on the demo laptop by Maged.

DermaScan suggests how urgently a skin lesion should be referred. **It is a student prototype, not a medical device. It does
not make a diagnosis, and you make every decision.**

## Before you start

- **What to use:** one dermoscopic image of one lesion, JPEG or PNG, up to 10 MB. Not a phone photo, a face or a whole body.
- **Do not type names or record numbers**, also not in the reason box. It is saved.
- **Starting the program:** `README.md`, "Run the real system". If the page shows "perception is mocked", the results are made
  up and must not be used.

## One case, step by step

1. **Type your reviewer ID** and press *Start session*. It is saved with every decision. There is no password.
2. **Choose the image.** Check the small preview.
3. **Fill in the age and the body site.** Leave them blank only if you do not know them: they can raise the urgency, so a blank
   can hide a reason to refer.
4. **Press *Assess*.** The form is locked until the result appears.
5. **Read the result.**
   - The coloured label and the line beside it are the recommendation.

     | Label | Meaning |
     |---|---|
     | Urgent | Suspected cancer pathway referral (NICE NG12) |
     | Routine | Non-urgent dermatology referral |
     | Monitor | Follow-up by the GP |
     | Cannot assess | No recommendation. Use your own judgement, or refer |

   - *Why* lists the reasons. *Also seen* lists weaker signs that did not change the result.
   - The heatmap shows where the model looked for its most likely class. It is not a map of the disease.
   - *Model output* holds the probabilities and the rules. **The melanoma percentage is too high on average. Read it as a
     score, not as a chance.**
6. **Record your decision.** If you disagree, or the image could not be assessed, a reason is required.
7. **Press *Save decision***, then *Start a new case*. A decision cannot be changed; assess the image again instead.

## Messages

| You see | What to do |
|---|---|
| "Age and body site not given…" | Add them if you can and assess again |
| "The form above has changed…" | The result below still belongs to the earlier image. Press *Assess* for the new one |
| "The case below has no decision yet" | Record the decision first |
| "The image looks blurred…" | Retake it in focus, or refer |
| "This does not look like a dermoscopic image…" | Check the file, or refer |
| "Cannot assess this file…" | Not a readable JPEG or PNG. Save it again as JPEG |
| "The case log is in use by another program…" | Close the program that has `caselog.db` open and try again |
| "Cannot reach the DermaScan server." | Start the server again (`README.md`) |

## What it cannot do

- **It often fails to refuse unsuitable photos:** 458 of 1,000 everyday photos got a recommendation in our test.
- It misses some cancers. On validation images, 11 of 176 cancer lesions had at least one image left at "monitor".
- It has never been tested on patients, on other cameras, or by skin tone. It cannot recognise squamous cell carcinoma.

## After use

- Open cases: `python -m app.caselog --db caselog.db --undecided`
- Delete the log at the end of the project: `python -m app.caselog --db caselog.db --delete --yes`
