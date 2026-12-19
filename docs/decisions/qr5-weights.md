# QR5 (reproducible release with weights): findings and recommended wording

**Status: RECOMMENDATION, 18 Dec 2026. QR5 is NOT complete.** It needs the `v0.2-design` / `v1.0-final` tag, this PR merged after a teammate review, and the assessor-access arrangement settled with the lecturer. The wording is unchanged until the project lead approves it.

## The criterion as written

- **Proposal, O6 (submitted, approved).** "tagged, reproducible release". Weights are not mentioned.
- **Design report draft, QR5 (not yet submitted).** "Split file hash checked in CI; every training run logged;
  tagged release with the weights".

## What was checked (18 Dec, in the owner's Kaggle session; read-only, no settings changed)

| Condition | Finding |
|---|---|
| Accessible to the intended assessors | **Not yet.** The dataset `alfaisalkhalid/dermascan-weights-v1` is private, with link sharing off. Collaborators: Alfaisal (owner) and Maged (viewer). **Abdelrahman and the lecturer have no access.** |
| Versioned | Yes. Version 1 (569.95 MB): 7 checkpoints, `SHA256SUMS.txt` and `README.md`. |
| Licence stated | **No.** Kaggle shows "Unknown" for our weights dataset. The HAM10000 copy we trained on is labelled CC BY-NC-SA 4.0 on Kaggle (uploader kmader), and its upstream on Harvard Dataverse declares CC BY-NC 4.0. Both are recorded separately in `licensing.md`. No licence is assigned to our weights until the open questions there are answered. |
| SHA-256 identifies the release weights | **Only inside Kaggle until this PR.** The repo held no checkpoint hashes, and the app did not verify them, although the design docs say weights are "checked against SHA-256 sums". This PR adds `weights/SHA256SUMS.txt` for the served checkpoint and a start-up check in `load_spec`. |
| Reproducible | **At the metrics level.** A seed-42 retrain reproduced every DERM-26 metric to 3 decimals. GPU training is not bit-for-bit deterministic, so a retrained file would have a different hash. |

## Recommended QR5 wording (for the design report)

> **QR5 Reproducible.** The split file's hash is checked in CI. Every training run is logged. Each deliverable is a
> tagged release whose notes list the SHA-256 of the served checkpoint, and the app refuses to start with any other
> file. Checkpoints are kept in versioned private storage. Access for the assessor follows the arrangement agreed
> with the lecturer. Retraining reproduces the reported metrics, not identical bytes.

This keeps the proposal's "tagged, reproducible release". The design-report draft's "tagged release with the
weights" does **not** promise public distribution: it does not say where the weights are kept or who can access
them. But it does imply that the weights are part of the release, and they are not. The recommended wording states
the actual arrangement (hash in the release, weights in private storage) and is honest about reproducibility.

## Actions for the dataset owner (access changes are the owner's decision)

**Paused at the project lead's request (18 Dec, 22:40).** Neither a licence nor wider access is set until the
terms are established (`docs/decisions/licensing.md`).

1. *After the HAM10000 terms are confirmed and the lecturer agrees:* add Abdelrahman and the lecturer as viewers.
   Alternatively, give the lecturer the private link-sharing URL.
2. *After confirmation:* label the checkpoints with the confirmed terms (see `licensing.md`).
3. At each tag (`v0.2-design`, `v1.0-final`), paste `weights/SHA256SUMS.txt` into the release notes.
