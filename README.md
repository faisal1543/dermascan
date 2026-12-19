# DermaScan — Human-in-the-Loop Cognitive Triage Assistant

SCSE3103 Cognitive Computing · Group Bravo · Semester 1, 2026/2027

DermaScan turns a dermoscopic image into a triage recommendation (urgent / routine / monitor)
with a visible explanation. A CNN perceives the lesion, a fuzzy-logic layer reasons over the
CNN's malignancy evidence, its uncertainty and patient risk factors, and a clinician confirms
or overrides every decision, which is logged for audit.

> **Not a medical device.** Educational prototype only. Not for diagnosis or patient self-screening.

## Team

| Member | Matric | Lead role |
|---|---|---|
| Alfaisal Khalid Abdulaziz Ahmed | A24CS0004 | Project manager; perception lead |
| Abdelrahman Zakaria Mohamed | A24CS4001 | Architecture and reasoning lead |
| Maged Abdulsalam Al-Shami | A24CS4020 | Application and quality lead |

## Milestones

| Deliverable | Due | Tag |
|---|---|---|
| Proposal | 16 Nov 2026 | `v0.1-proposal` |
| Design | 21 Dec 2026 | `v0.2-design` |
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

Python 3.10–3.12 (CI uses 3.10; PyTorch 2.7 has no wheels for 3.13 yet).

```
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pytest -q
```

## Run the API (DERM-13)

```
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/ for the review screen (DERM-16), or http://127.0.0.1:8000/docs
to try the API directly.

**Demo and release: start from the release spec only.** Put `resnet18-baseline.pt` in `weights/`, then
`DERMASCAN_ENSEMBLE=weights/single-resnet18-baseline-none.json DERMASCAN_THREADS=6 uvicorn app.main:app`
(PowerShell: `$env:DERMASCAN_ENSEMBLE="weights\single-resnet18-baseline-none.json"; $env:DERMASCAN_THREADS="6"`).
Started this way, the checkpoint's SHA-256 is checked against the spec and a different file stops the server. The
`DERMASCAN_CHECKPOINT` route below is for development only and does **not** check the hash.

**Real CNN, development only (DERM-17):** point `DERMASCAN_CHECKPOINT` at a trained `best.pt` (from `perception/train.py`;
weights are not in git) before starting the server, e.g.
`DERMASCAN_CHECKPOINT=runs/resnet18-baseline/best.pt uvicorn app.main:app`. The API then runs the CNN
with the training evaluation transform, the stored temperature and a Grad-CAM heatmap
(`perception/inference.py`). No hash check on this route.
**Ensemble (DERM-28):** to serve the DERM-26 ensemble instead of one checkpoint, write a spec with
`python -m perception.ensemble --selection selection.json --out weights/ensemble.json` (put the member
checkpoints next to it as `<name>.pt`) and start the server with `DERMASCAN_ENSEMBLE=weights/ensemble.json`. Set `DERMASCAN_THREADS` to fix the number of CPU threads (6 is fastest on the demo laptop; unset keeps PyTorch's default).
The spec pins each member's temperature and the ensemble temperature from the validation selection, so the
live probabilities match the scored ones. Check the CPU time per case on the demo laptop (O6, under 3 s).
A single model without TTA runs one forward pass per case (the Grad-CAM pass gives the probabilities too).

**Out-of-scope check (DERM-28):** add `"ood": "ood-<model>.npz"` to the spec (written on Kaggle by
`python -m perception.fit_ood`; rule and thresholds in its docstring). Blurred photos and images that are
not dermoscopic skin images then get `cannot_assess` with a reason the screen explains. Without the file,
every decodable image is assessed.

**Bad checkpoint:** the server loads the model once, at start-up, and stops with an error if a checkpoint
is missing, has another class order or does not fit the architecture. Fix the path or file and restart;
a broken model never reaches a case.

The end-to-end proof of concept is `scripts/poc_end_to_end.py` (Kaggle notebook
`notebooks/derm17_poc_end_to_end.ipynb`, results in `results/derm17_poc/`).

Without a checkpoint, perception is **mocked**: the image's hash picks one of the 10 made-up cases in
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
