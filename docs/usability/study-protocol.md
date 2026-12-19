# O4 usability study protocol (DERM-31, DERM-34)

**Status: DRAFT. Ethics status: NOT YET CONFIRMED by the institution (section 8). No participant is contacted until
the lecturer (or the UTM Research Ethics Committee) confirms what this course study needs.** Prepared 18 Dec 2026 for Maged Al-Shami (owner of DERM-31 and DERM-34).

## 0. Scope (project lead's decision, 18 Dec 2026)

- **Minimum scope.** Six consenting participants and the standard 10-item SUS questionnaire, which delivers O4 as
  written in the submitted proposal.
- **Dropped.** The optional "with/without-tool" comparison in DERM-34 is dropped. It was never part of O4.
- **O4 is kept.** It is an objective in the submitted proposal, so it is only removed if the lecturer agrees.
- **Recruitment.** Nothing happens until the ethics question in section 8 is answered.

## 1. Aim and what the study can show

- **Aim.** Measure how usable the DermaScan review screen is, using the System Usability Scale (SUS; Brooke, 1996).
- **O4 target (proposal).** Mean SUS ≥ 68 from at least 6 consenting participants.
- **What the study measures.** Usability only: whether people can work the screen and how easy they find it.
- **What it does not show.**
  - It does not measure diagnostic accuracy, clinical safety or whether the tool improves decisions.
  - Participants are classmates acting as proxy clinicians (as the proposal states), not GPs. That is a stated
    limitation, and no result is reported as a clinician's view.

## 2. Participants

- **Who.** At least 6, and up to 10, adults who are SCSE3103 classmates or other university students. They take
  the role of a GP. None of them is a DermaScan team member.
- **Inclusion.** Aged 18 or over, can read English, and agrees to take part. No medical background is needed.
- **Exclusion.** Anyone who helped build or review DermaScan.
- **Voluntary.** Taking part has no effect on anyone's grades. A participant may stop at any time without giving
  a reason. Their responses are deleted if they withdraw **before leaving the session**. After that, the responses
  carry only a code with no link to the name, so they cannot be traced or removed. The information sheet says so.

## 3. Setting and materials

- **Machine.** The demo laptop, running the tagged release (`uvicorn app.main:app`) with the served model,
  offline, at 127.0.0.1.
- **Images.** Six images, all from the **validation** split, fixed in advance and listed in
  `results/usability/session_cases.csv`, to be chosen by the team before recruitment:
  - two cases the system sends urgent, one routine and one monitor;
  - one image that fails the out-of-scope check (a non-skin photo from the OOD set);
  - one case where the recommendation should be overridden.

  No test-split image is ever used.
- **Forms.**
  - The participant pack (`participant-pack.md`): information sheet, consent form, task sheet and the SUS
    questionnaire, printed or as an offline form.

## 4. Session (about 20 minutes, one participant at a time)

1. Welcome. The participant reads the information sheet and signs the consent form (paper copies are kept apart
   from the responses).
2. The facilitator gives the participant a code (P01, P02, …). Only this code appears on the task sheet and the
   questionnaire.
3. The participant does the six tasks on the task sheet without help. The facilitator only says "please do what you
   would do", and notes whether each task was completed, with no timing pressure.
4. The participant fills in the SUS questionnaire on their own.
5. Debrief. The participant is reminded that DermaScan is a student prototype, not a diagnostic tool.

The facilitator is one team member. A second team member may take notes. Sessions are not recorded on audio or
video.

## 5. Data and privacy

- **What is collected.** The participant code, the session date, the 10 SUS answers, which tasks were completed,
  and free-text notes. No name, student ID, email or demographic data goes with the responses.
- **Consent forms** carry names and are stored separately, on paper, by the facilitator. They are destroyed at
  project end (21 Jan 2027) unless the course requires them.
- **Case log.** The study uses the app's case log with reviewer IDs P01–P10. The log is deleted after the study
  (`python -m app.caselog --delete --db caselog.db --yes`). It holds no images.
- **Where responses go.** `results/usability/sus_responses.csv` (template: `sus_responses_template.csv`).
  Only pseudonymous data is committed to git.

## 6. Analysis (pre-registered)

- **Scoring.** `python -m usability.sus --responses results/usability/sus_responses.csv --out results/usability`.
  Odd items contribute (response − 1), even items (5 − response), and the sum is multiplied by 2.5 (Brooke, 1996).
- **Incomplete forms.** A questionnaire with any item blank or out of range is incomplete: it is counted and
  reported, not imputed, and left out of the mean.
- **What is reported.** n, the mean, the SD and the 95% t interval. Task completion is reported per task.
- **O4 judgement.** O4 is judged on the mean, with at least 6 complete questionnaires. The report also says whether
  the interval's lower bound clears 68: with about 6 people the interval is wide, so a mean above 68 is weak
  evidence.
- **Reported as they are.** Every score is reported, including a mean below 68. Problems that participants hit are
  listed as usability findings, and any fixes made afterwards are logged (DERM-34).

## 7. Risks

- **Minimal risk.** The study uses public, de-identified images.
- **Possible upset.** A participant might find a cancer-related image upsetting. The information sheet says
  so, and the participant may skip any task.

## 8. Approvals needed before recruitment

| Approval | Who | Status |
|---|---|---|
| Whether this course study needs formal ethics review (project brief, Section 8) | Lecturer (course owner); UTM Research Ethics Committee (ethics@utm.my) if she is unsure | **Open.** The project lead's view (18 Dec) is that none is needed, but he asked for it to be checked against the actual requirements. UTM's Research Ethics Committee reviews "any research involving human" participants before it starts (research.utm.my/office/ethics). Whether a course usability evaluation with classmates counts as such research is the lecturer's call. The project brief (Section 8) was not available to check. Informed consent and anonymous responses stay either way |
| Approval of this protocol and the participant pack | Project lead and the team | Draft |
| The six session images chosen from validation | Team | **Proposed** in `results/usability/session_cases.csv`: five validation images plus one out-of-scope photo. **Maged re-checks** each case's urgency under the frozen rules and model before recruitment. Case 4 (the override task) relies on a benign image being sent urgent. Case 1 (ISIC_0024315) is also the DERM-17 proof-of-concept image, so participants must not have seen the PoC video |

Recruitment starts only when every row says approved. The date and the approver go in this table.

## Reference

Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester and
I. L. McClelland (Eds.), *Usability Evaluation in Industry* (pp. 189–194). Taylor & Francis. The SUS is free to use
with acknowledgement of the source.

## Draft email to the lecturer (to send from the project lead's university email)

> Dear Dr Hiew,
>
> Two questions about our SCSE3103 project (DermaScan, Group Bravo):
>
> 1. **Usability session.** Our proposal's objective O4 is a System Usability Scale score from at least 6
>    participants. We plan 20-minute sessions with 6 classmates acting as GPs. They use our prototype on public
>    HAM10000 images and fill in the anonymous 10-item SUS. No personal or health data is collected, and consent
>    forms are kept apart from the answers. Does this need UTM Research Ethics Committee approval, or is your approval
>    as course lecturer enough? If formal approval is needed and cannot be obtained in time, may we report O4 as not
>    done, with the reason?
> 2. **Model weights.** Our model was trained on HAM10000. The Kaggle copy we used is labelled CC BY-NC-SA 4.0, and
>    the original Harvard Dataverse record is CC BY-NC 4.0. Would you like access to the trained weights for
>    assessment, and is a private, non-public share acceptable to the course? We do not plan to publish them.
>
> Our protocol is attached. Thank you,
> Alfaisal (Group Bravo)
