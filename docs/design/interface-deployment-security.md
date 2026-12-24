# Design report sections: interface, deployment, security and privacy (DERM-21)

Author: Maged Al-Shami (application and quality lead). Written 18 Dec 2026 for the design report due
21 Dec. Numbers come from the repository on that date. Served-model paragraph updated 18 Dec (ResNet-18, provisional).

## 1. Interface design

The review screen is one web page that walks a clinician through four steps. Each step maps to a
requirement in the proposal: the clinician sees why the system recommends something, and makes and
owns the final decision (O3).

| Step | What the clinician does | What the screen shows | Why |
|---|---|---|---|
| 1. Reviewer | Types a reviewer ID once per browser tab | ID in the header, with "Change" | Every decision in the log has a name. There is no login (a stated limitation) |
| 2. New case | Picks the image, adds age and body site if known | Preview of the image, the "not a diagnosis" banner | Age and site are optional, but they can raise the urgency, so a blank field can leave a result less urgent than it should be: 88 of 1,503 validation images with both blank (`results/derm31_blank_context/`). The form and the result say so |
| 3. Recommendation | Reads the result | Urgency badge and its NICE NG12 meaning, score, the image beside its Grad-CAM heatmap, plain-language reasons. Model details (uncertainty, the 7 probabilities, rule codes, versions) are folded under "Model output" | GP-level wording first; the evidence is one click away for anyone who wants it |
| 4. Decision | Confirms or overrides | Nothing is pre-selected, so agreeing takes an active choice. A reason becomes required as soon as the choice differs, and is always required for "cannot assess" | Overrides are expected and recorded, never blocked (O3) |

![Upload step](img/fig-upload.png)

*Figure A. Steps 1 and 2: reviewer in the header, the safety banner, image preview and the two optional
context fields.*

![Recommendation for an urgent case](img/fig-result-urgent.png)

*Figure B. Step 3 for an urgent case. The heatmap shows where the model looked for its top class and
names the model it came from (for an ensemble it is one member's view, not the whole ensemble's).*

![Override saved with a reason](img/fig-override-saved.png)

*Figure C. Step 4: the clinician overrides "urgent" to "routine". The reason is required and the saved
line confirms what went into the audit log.*

![Cannot assess](img/fig-cannot-assess.png)

*Figure D. An image that fails the out-of-scope check. The screen says why and what to do, shows no
heatmap and no class probabilities (nothing that reads like a diagnosis), and still asks for a decision
with a reason, so the case is closed in the log.*

The figures are rendered from the real screen code (`app/static/`) with illustrative inputs: a drawn
test image and a drawn heatmap, not model outputs. The urgency, score and reasons in Figure B are the
real fuzzy layer's output for the shown probabilities.

**Wording choices.** Urgency labels use the NICE NG12 pathway names rather than time promises
("suspected cancer pathway referral", not "seen within 2 weeks"). Class names are written out in full
("Actinic keratosis / intraepidermal carcinoma"). Rule codes (F2, R1) appear only under "Model output".
When the app runs without a model, a note says the numbers are mocked.

**Interface to the backend (contract C3).** The page talks only to the documented API:

| Endpoint | Purpose | Errors the screen handles |
|---|---|---|
| `POST /api/assess` | Image + optional age and site + reviewer ID → case ID, C1, C2, notice | 400 `invalid_image` (shown as "Cannot assess this file"), 413 `image_too_large`, 422 `invalid_age`, `invalid_site`, `invalid_clinician`, `invalid_request` |
| `POST /api/cases/{id}/decision` | Final decision, reason, reviewer | 409 already decided, 422 `override_reason_required`, `invalid_decision` |
| `GET /api/cases/{id}` | One logged case | 404 |
| `GET /health` | Status, model and rules versions | |

Every error has the same shape, `{"error", "message"}`, and unexpected server errors return
`internal_error` without a stack trace.

## 2. Deployment plan

DermaScan runs as one process on the demo laptop, with no internet connection needed during the demo.

| Part | Runs where | Detail |
|---|---|---|
| Training, tuning, OOD fitting | Kaggle (GPU) | Notebooks in `notebooks/`; outputs are checkpoints, rule files and the OOD file |
| API + review screen | Demo laptop, CPU | `uvicorn app.main:app` serves the API and the static page from the same address (`127.0.0.1:8000`), so nothing is exposed to the network |
| Model | Loaded once at start-up | Chosen by a spec file: `DERMASCAN_ENSEMBLE=weights/<spec>.json`. Weights are not in git; they are checked against SHA-256 sums |
| Case log | SQLite file `caselog.db` on the laptop | Created on first use; deleted at project end |

**Which model is served.** ResNet-18 without test-time augmentation, provisionally (18 Dec; final confirmation
before the 3 Jan freeze, `docs/decisions/served-model.md`). It was measured on the demo laptop (Intel i7-13620H,
CPU only, full live path including Grad-CAM, one pass per case):

- ResNet-18: 0.21 s per case.
- ConvNeXt-Small 288 without TTA: 1.06 s.
- The 3-model ensemble: 6.9 s, which misses O6.

The pre-registered near-tie rule picks ResNet-18, because it is within 0.01 balanced accuracy of ConvNeXt-Small and
faster (0.794 vs 0.797; difference +0.003, 95% CI −0.051 to +0.051). Maged agreed on DERM-28 (18 Dec). An earlier
draft of this section recommended ConvNeXt-Small, before the rule was applied to the laptop timings. Set
`DERMASCAN_THREADS=6` on the demo laptop.

**Start-up and failure behaviour.**

1. `pip install -r requirements.txt` (Python 3.10 to 3.12), unzip the weights into `weights/`, check the sums.
2. Start the server with the spec. A missing or wrong checkpoint stops the server at start-up with an
   error, so a broken model never reaches a case.
3. Open `http://127.0.0.1:8000/`. `/health` shows the model and rules versions that every log row records.

**Fallbacks for the demo.** If the model cannot be loaded on the day, the same screen runs on mocked
perception (clearly labelled) so the flow can still be shown, and the recorded backup video
(DERM-38) shows the real model. The release is tagged (`v0.2-design` now, `v1.0-final` for the
prototype) so the demo runs a fixed version.

## 3. Security and privacy controls

| Risk | Control | Where | Evidence |
|---|---|---|---|
| Patient images kept or leaked | DermaScan does not write uploaded images to disk: the server holds an upload in memory (`app/limits.py`) and drops it after the assessment. The log keeps a SHA-256 hash, the outputs, the reviewer ID, decision and reason | `app/limits.py`, `app/service.py`, `app/caselog.py` | A test uploads a 9 MB file and checks that no temporary file is made; tests check that the log has no image |
| Case log outliving the project | Log stays on the demo laptop, excluded from git (`*.db`), deleted at project end with `python -m app.caselog --delete --db caselog.db --yes` | `.gitignore`, `app/caselog.py` | Delete command tested |
| Malformed or hostile uploads | Images are checked by decoding them, not by name; only the JPEG and PNG decoders are available; a request over about 10 MB is refused while it arrives; an image over 50 million pixels is refused before decoding | `app/limits.py`, `app/validation.py` | Tests for empty, truncated, oversize, renamed, other-format and many-pixel files |
| Images the model was not built for | Out-of-scope check before any label: sharpness test and Mahalanobis distance on CNN features; failure gives "cannot assess, refer" | `perception/ood.py` | Tests: non-skin photo, blurry image, corrupt file |
| Misreading the output as a diagnosis | "Not a diagnosis" banner on every screen and notice in every API response; no probabilities shown for cannot-assess cases | `app/static/` | Screen wording tests |
| Script injection in the page | All text is inserted with `textContent`, never `innerHTML` | `app/static/app.js` | Code review |
| SQL injection | Parameterised queries only | `app/caselog.py` | Code review |
| Leaking internals | One error shape; unexpected errors are logged server-side and return `internal_error` with no stack trace | `app/main.py` | Test with a failing service |
| Secrets in the repository | The app needs no keys. The Hugging Face token for Derm Foundation lives only in Kaggle secrets; `.env` is git-ignored | `.gitignore` | Repository check before each tag |
| Unattributed decisions | Reviewer ID required on every assessment and decision; a case can be decided once | `app/validation.py`, `app/caselog.py` | 409 test |
| Licence breach | HAM10000 is non-commercial only (Kaggle copy used: CC BY-NC-SA 4.0; upstream Dataverse: CC BY-NC 4.0). The trained weights have no licence assigned and are kept private (`docs/decisions/licensing.md`). Caltech 101 (OOD photos) is CC BY 4.0. Derm Foundation is used under Google's Health AI Developer Foundations terms, for comparison only | `data/README.md` | |
| Supply-chain drift | Dependencies pinned; CI runs the tests on every pull request | `requirements*.txt`, GitHub Actions | CI history |

**Residual risks, stated plainly.** There is no real login, so a reviewer ID can be typed by anyone at
the laptop. **The out-of-scope check misses its target, so FR4 is not met:** it
refused 54.2% of 1,000 everyday photos against a target of 95%, so an unsuitable image can still get a
recommendation. It also refused 32 of 1,503 real validation images (2.1%). Faces and phone photos of skin were not tested. The OOD thresholds are set on HAM10000 only,
so performance on other dermatoscopes is unknown. All of these are listed as limitations in the final report.
