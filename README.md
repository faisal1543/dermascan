# DermaScan — Human-in-the-Loop Cognitive Triage Assistant

SCSE3103 Cognitive Computing · Group Bravo · Semester 1, 2026/2027

DermaScan turns a dermoscopic image into a triage recommendation (urgent / routine / monitor)
with a visible explanation. A CNN perceives the lesion, a fuzzy-logic layer reasons over the
CNN's malignancy evidence, its uncertainty and patient risk factors, and a clinician confirms
or overrides every decision, which is logged for audit.

> **Not a medical device.** Educational prototype only. Not for diagnosis or patient self-screening.

## Team

| Member | Lead role |
|---|---|
| Alfaisal Khalid Abdulaziz Ahmed | Project manager; perception lead |
| Abdelrahman Zakaria Mohamed | Architecture and reasoning lead |
| Maged Abdulsalam Al-Shami | Application and quality lead |

Matric numbers are on the cover of each submitted report, not in this public repository.

## Milestones

| Deliverable | Due | Tag |
|---|---|---|
| Proposal | 16 Nov 2026 | `v0.1-proposal` |
| Design | 21 Dec 2026 (not submitted yet: waiting for the submission link) | `v0.2-design` |
| Prototype + final report | 21 Jan 2027 | `v1.0-final` |
| Presentation + demo | 21 Jan 2027 | — |

## Data

HAM10000 (Tschandl, Rosendahl & Kittler, 2018), CC BY-NC 4.0:
https://doi.org/10.7910/DVN/DBW86T — download it locally into `data/`. It is not committed.

## Project tracking

Jira: https://graduate-team-az9eb22g.atlassian.net/jira/software/projects/DERM/boards/34
(private project DERM). Put the Jira key in every branch, commit and pull request, e.g. `DERM-12`.

## Repository layout

```
perception/   dataset, CNN models, training, evaluation      (Alfaisal)
reasoning/    fuzzy variables, rules, explanations           (Abdelrahman)
app/          FastAPI backend, review screen, case log       (Maged)
tests/        pytest: split checks, rules, API, validation
splits/       frozen lesion-grouped split (W2)
experiments/  log.csv — every training run
results/      final tables and figures (W8)
notebooks/    exported Kaggle notebooks
docs/         ground-rules.md, contracts.md, meetings/, CHANGELOG.md, ai-use-log.md
data/         NOT committed — see data/README.md
```

## Setup

Python 3.10 (CI uses 3.10; 3.11 and 3.12 should work, and PyTorch 2.7 has no wheels for 3.13).

```
git clone https://github.com/faisal1543/dermascan && cd dermascan
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pytest -q
```

There are two ways to run it. They look the same on screen except for the banner, so know which one you started.

| | What you get | Needs |
|---|---|---|
| **The real system** | ResNet-18, calibration, out-of-scope gate, fuzzy rules | Two private files |
| **The screen with made-up results** | The same screen and rules on 10 invented cases. For development only | Nothing |

## Run the real system

**1. Get the two files.** Neither is in git, and the server does not start without both.

| File, in the folder `weights/` | What it is | SHA-256 |
|---|---|---|
| `resnet18-baseline.pt` | The trained ResNet-18 | `1eb132e5ba4ac684f292f314424b2552b4b3b5add0fff1b4d3261da70fb70ace` |
| `ood-resnet18-baseline.npz` | The out-of-scope gate fitted for it | `a46dfaedc444f12a7b2f3fea9c6ae49fa3fbb53bf9a13a876f890ca85b33107f` |

They are in the private Kaggle dataset `alfaisalkhalid/dermascan-weights-v1`, version 3 or later. Only its owner,
Alfaisal, can give access. Whether the course assessor gets access is a team decision that is still open
(`docs/decisions/qr5-weights.md`). The files were trained on HAM10000, so use them for non-commercial work only.

**2. Check them** (optional: the server checks both hashes itself).

```
cd weights && sha256sum -c SHA256SUMS.txt && cd ..
Get-FileHash weights\*.pt, weights\*.npz -Algorithm SHA256        # Windows PowerShell
```

**3. Start the server.** `DERMASCAN_REQUIRE_MODEL=1` makes it refuse to start with made-up results.

macOS or Linux:

```
DERMASCAN_REQUIRE_MODEL=1 DERMASCAN_ENSEMBLE=weights/single-resnet18-baseline-none.json \
    DERMASCAN_THREADS=6 uvicorn app.main:app
```

Windows PowerShell:

```
$env:DERMASCAN_REQUIRE_MODEL="1"
$env:DERMASCAN_ENSEMBLE="weights\single-resnet18-baseline-none.json"
$env:DERMASCAN_THREADS="6"
uvicorn app.main:app
```

**4. Check that it is the real one.** Open http://127.0.0.1:8000/health. It must say
`"model_version":"cnn-resnet18-baseline-none-v1"`. Then open http://127.0.0.1:8000/ for the review screen.

If the server stops at start-up, the last line of the message says why:

| Message | Cause |
|---|---|
| `gate file not found` or `checkpoint not found` | A file is missing from `weights/` |
| `does not match the release hash` | A wrong, old or damaged file. Download it again |
| `not a usable gate`, `does not belong to this model` | The gate was made for another model, or is damaged |
| `no model is configured` | `DERMASCAN_ENSEMBLE` is not set in this window |

It never falls back to made-up results when a model is configured.

## Run the screen with made-up results

```
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/ for the review screen or http://127.0.0.1:8000/docs to try the API. A banner on every
result says that the numbers are not model predictions.

## Other ways to start (development only)

- **One checkpoint:** `DERMASCAN_CHECKPOINT=runs/resnet18-baseline/best.pt uvicorn app.main:app`. It uses the temperature
  stored in the checkpoint. There is **no hash check and no out-of-scope gate** on this route.
- **An ensemble (DERM-28):** point `DERMASCAN_ENSEMBLE` at another spec from `weights/`. Write new ones with
  `python -m perception.ensemble --selection selection.json --out weights/ensemble.json`. The ensembles take 6.9 to 19.9 s
  per case on the demo laptop, over the 3 s limit.
- **Threads:** `DERMASCAN_THREADS` fixes the number of CPU threads. 6 is fastest on the demo laptop.

**Out-of-scope gate (DERM-28).** `python -m perception.fit_ood` fits it on Kaggle; the rule and thresholds are in its
docstring. The served spec names the file (`ood`) and its hash (`ood_sha256`). Blurred pictures, and pictures far from the
training images, get `cannot_assess` with a reason. **It is not reliable for non-skin photos:** it refused 54.2% of 1,000
everyday photos, against a target of 95% (`results/derm28_ood/`).

The end-to-end proof of concept is `scripts/poc_end_to_end.py` (Kaggle notebook
`notebooks/derm17_poc_end_to_end.ipynb`, results in `results/derm17_poc/`).

Without a configured model, perception is **mocked**: the image's hash picks one of the 10 made-up cases in
`reasoning/fake_cases.json`, and the real fuzzy layer turns it into a recommendation. The outputs
are not model predictions.

Every assessment and decision is written to a SQLite case log, `caselog.db` in the folder you run
from (set `DERMASCAN_DB` to use another path). It stores the image hash, never the image. Check or
delete it (proposal Section 6: deleted at project end):

```
python -m app.caselog --db caselog.db             # number of cases
python -m app.caselog --db caselog.db --delete --yes
```

See `CONTRIBUTING.md` for the team workflow, `docs/ground-rules.md` for the rules every result
depends on, and `CONTRIBUTIONS.md` for the contribution log.

To confirm every image in the split decodes (run where HAM10000 is available, e.g. Kaggle):

```
python -m perception.check_images --images /kaggle/input --splits splits/splits.csv
```

## Licence

Code: MIT (see `LICENSE`). The HAM10000 data (Kaggle copy labelled CC BY-NC-SA 4.0; upstream Harvard Dataverse CC BY-NC 4.0; see `docs/decisions/licensing.md`), Google's Derm Foundation model
(Health AI Developer Foundations terms) and any weights trained on HAM10000 keep their own terms
and are not redistributed here.
