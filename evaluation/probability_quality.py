"""How good are the probabilities of the two laptop-feasible models? Validation only (audit N2).

    python -m evaluation.probability_quality --out results/derm29_probability_quality

The served-model rule compares balanced accuracy. The fuzzy rules read the probabilities themselves, so this compares
those: Brier score, melanoma ECE and top-class error, with a paired lesion bootstrap of the differences.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluation.guard import ROOT, split_rows

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
FOLDER = ROOT / "results" / "derm53_calibration"
MODELS = {"ResNet-18, no TTA (served)": "val_predictions_resnet18-baseline-none.csv",
          "ConvNeXt-Small 288, no TTA": "val_predictions_convnext-small-288-none.csv"}


def load(name: str, lesion: dict[str, str]):
    with open(FOLDER / name, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["image_id"])
    if [r["image_id"] for r in rows] != sorted(lesion):
        raise ValueError(f"{name} is not exactly the validation split (Ground rule 2)")
    return (np.array([[float(r[f"p_{c}"]) for c in CLASSES] for r in rows]),
            np.array([CLASSES.index(r["dx"]) for r in rows]), np.array([lesion[r["image_id"]] for r in rows]))


def binary_ece(p, hit, bins=15) -> float:
    idx = np.clip(np.ceil(p * bins).astype(int) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - hit[idx == b].mean()) for b in range(bins)
                     if (idx == b).any()))


def run(n_boot=2000, seed=42) -> dict:
    lesion = {r["image_id"]: r["lesion_id"] for r in split_rows("val")}
    per_image, out = {}, {"n_images": len(lesion), "n_lesions": len(set(lesion.values())), "models": {}}
    for label, name in MODELS.items():
        p, y, groups = load(name, lesion)
        brier = ((p - np.eye(7)[y]) ** 2).sum(axis=1)
        wrong = (p.argmax(axis=1) != y).astype(float)
        per_image[label] = (brier, wrong)
        out["models"][label] = {"brier": float(brier.mean()), "wrong_top_class": float(wrong.mean()),
                                "melanoma_ece": binary_ece(p[:, 4], (y == 4).astype(float))}
    (b0, w0), (b1, w1) = per_image.values()
    _, code = np.unique(groups, return_inverse=True)
    size = np.bincount(code)
    rng, diffs = np.random.default_rng(seed), {"brier": b0 - b1, "wrong_top_class": w0 - w1}
    sums = {k: np.bincount(code, weights=d) for k, d in diffs.items()}
    draws = rng.integers(0, len(size), (n_boot, len(size)))
    out["served_minus_other"] = {
        k: {"difference": float(diffs[k].mean()),
            "ci95": [float(v) for v in np.percentile(sums[k][draws].sum(1) / size[draws].sum(1), [2.5, 97.5])]}
        for k in diffs}
    return out


def report(r: dict) -> str:
    d = r["served_minus_other"]
    lines = ["# Quality of the probabilities: served model against the alternative (validation)", "",
             f"{r['n_images']:,} validation images of {r['n_lesions']:,} lesions, calibrated probabilities. Lower is better in "
             "every column. Rebuild: `python -m evaluation.probability_quality --out results/derm29_probability_quality`.", "",
             "| Model | Brier score (7 classes) | Melanoma ECE (15 bins) | Wrong top class |", "|---|---|---|---|"]
    lines += [f"| {k} | {m['brier']:.3f} | {m['melanoma_ece']:.3f} | {100 * m['wrong_top_class']:.1f}% |"
              for k, m in r["models"].items()]
    b, w = d["brier"], d["wrong_top_class"]
    lines += ["", f"**Served minus alternative** (paired lesion bootstrap, 95% CI): Brier {b['difference']:+.3f} "
              f"({b['ci95'][0]:+.3f} to {b['ci95'][1]:+.3f}); wrong top class {100 * w['difference']:+.1f} points "
              f"({100 * w['ci95'][0]:+.1f} to {100 * w['ci95'][1]:+.1f}).", "",
              "Balanced accuracy, the registered measure, does not separate them (0.794 and 0.797). What to do about it is a "
              "team decision: `docs/decisions/served-model.md`, section 9.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    r = run()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "probability_quality.json").write_text(json.dumps(r, indent=2) + "\n")
    (a.out / "README.md").write_text(report(r))
    print(report(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
