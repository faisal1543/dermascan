# DermaScan v1.0-final (DRAFT, not released)

DermaScan is a student prototype that suggests how urgently a skin lesion on a dermoscopic image should be referred. A clinician
makes every decision. **Not a medical device. Not for diagnosis.**

**What is in it:** ResNet-18 (temperature 1.4213), an out-of-scope check, fuzzy rules `fuzzy-v0.2`, a review screen and an audit log.

| File, not in this release | SHA-256 |
|---|---|
| `resnet18-baseline.pt` | `1eb132e5ba4ac684f292f314424b2552b4b3b5add0fff1b4d3261da70fb70ace` |
| `ood-resnet18-baseline.npz` | `a46dfaedc444f12a7b2f3fea9c6ae49fa3fbb53bf9a13a876f890ca85b33107f` |

The server refuses to start with any other file. How to get them: [**to be filled in after the team's decision**].

**Results**

| Objective | Target | Result |
|---|---|---|
| O1 perception | Balanced accuracy and melanoma recall at least 0.75 | [**sealed test, not run**] |
| O2 triage | 85% of melanoma lesions urgent, 95% of malignant lesions referred, fewer benign urgent than both baselines | [**sealed test, not run**]. Validation: not met |
| O3 human in charge | Every case decided; invalid images refused | Decisions enforced by the API. **FR4 not met:** 54.2% of everyday photos refused, target 95% |
| O4 usability | SUS at least 68, 6 people | [**not run**] |
| O5 trustworthy | ECE at most 0.10; subgroup gaps at most 5 points or explained | [**sealed test, not run**] |
| O6 engineering | 95th percentile under 3 s on the laptop | [**not measured**] |

**Known limits:** see `docs/model_card.md`, section 9. **Set-up:** `README.md`. **Changes from the design:** `docs/CHANGELOG.md`.
