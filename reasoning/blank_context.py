"""What a blank age or body site does to the recommendation, on validation (audit N3).

    python -m reasoning.blank_context --out results/derm31_blank_context

The context rules (F3 and F4) can only raise a recommendation. Leaving age and site blank therefore never lowers a
result below the image evidence alone, but it does remove a possible raise: the same patient can get a less urgent
result than with the fields filled in. This script counts how often that happens with the served model and the
active rules. Validation images only; the out-of-scope check is not included, as in the other rule comparisons.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from evaluation.guard import ROOT, split_rows
from reasoning.fuzzy import CATEGORY_ORDER, MALIGNANT, TriageEngine

PREDICTIONS = ROOT / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"
SETTINGS = {"as_recorded": (True, True), "age_blank": (False, True), "site_blank": (True, False),
            "both_blank": (False, False)}


def load(predictions: Path = PREDICTIONS) -> list[dict]:
    lesion = {r["image_id"]: r["lesion_id"] for r in split_rows("val")}
    with open(predictions, newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["image_id"] for r in rows} != set(lesion) or len(rows) != len(lesion):
        raise ValueError("the predictions are not exactly the validation images (Ground rule 2)")
    for r in rows:
        r["lesion_id"] = lesion[r["image_id"]]
        r["age_"] = float(r["age"]) if r["age"] and not math.isnan(float(r["age"])) else None
        r["c1"] = {k: float(v) for k, v in r.items() if k.startswith("p_") or k == "entropy"}
    return rows


def triage(rows: list[dict], engine: TriageEngine, use_age: bool, use_site: bool) -> list[str]:
    return [engine.assess(r["c1"], age=r["age_"] if use_age else None,
                          site=r["localization"] if use_site else None)["urgency"] for r in rows]


def count(rows, urgency, keep, ok) -> dict:
    """k of n images, and k of n lesions where every image qualifies (the team's O2 definition)."""
    images, lesions = [0, 0], {}
    for r, u in zip(rows, urgency):
        if keep(r):
            images[0] += ok(u)
            images[1] += 1
            lesions.setdefault(r["lesion_id"], []).append(ok(u))
    return {"images": images, "lesions": [sum(all(v) for v in lesions.values()), len(lesions)]}


def run(predictions: Path = PREDICTIONS) -> dict:
    rows, engine = load(predictions), TriageEngine()
    results = {name: triage(rows, engine, *use) for name, use in SETTINGS.items()}
    base, order = results["as_recorded"], CATEGORY_ORDER.index
    out = {"rules_version": engine.version, "model_version": rows[0]["model_version"], "n_images": len(rows),
           "age_recorded": sum(r["age_"] is not None for r in rows),
           "site_recorded": sum(r["localization"] != "unknown" for r in rows), "settings": {}}
    for name, urgency in results.items():
        out["settings"][name] = {
            "melanoma_urgent": count(rows, urgency, lambda r: r["dx"] == "mel", lambda u: u == "urgent"),
            "malignant_referred": count(rows, urgency, lambda r: r["dx"] in MALIGNANT, lambda u: u != "monitor"),
            "benign_urgent": count(rows, urgency, lambda r: r["dx"] not in MALIGNANT, lambda u: u == "urgent"),
            "lower_than_recorded": sum(order(u) < order(b) for u, b in zip(urgency, base)),
            "higher_than_recorded": sum(order(u) > order(b) for u, b in zip(urgency, base)),
        }
    return out


def cell(pair) -> str:
    return f"{pair[0]:,}/{pair[1]:,} ({100 * pair[0] / pair[1]:.1f}%)"


def report(res: dict) -> str:
    label = {"as_recorded": "As recorded", "age_blank": "Age blank", "site_blank": "Site blank",
             "both_blank": "Both blank"}
    lines = [
        "# Blank age and body site: effect on the recommendation (validation)", "",
        f"Model `{res['model_version']}`, rules `{res['rules_version']}`, {res['n_images']:,} validation images "
        f"({res['age_recorded']:,} with an age, {res['site_recorded']:,} with a body site). The out-of-scope check is "
        "not included. Rebuild: `python -m reasoning.blank_context --out results/derm31_blank_context`.", "",
        "| Context | Less urgent than as recorded | More urgent | Melanoma lesions urgent (target 85%) | "
        "Malignant lesions referred (target 95%) | Melanoma images urgent | Benign images urgent |",
        "|---|---|---|---|---|---|---|"]
    for name, s in res["settings"].items():
        lines.append(f"| {label[name]} | {s['lower_than_recorded']} | {s['higher_than_recorded']} | "
                     f"{cell(s['melanoma_urgent']['lesions'])} | {cell(s['malignant_referred']['lesions'])} | "
                     f"{cell(s['melanoma_urgent']['images'])} | {cell(s['benign_urgent']['images'])} |")
    blank = res["settings"]["both_blank"]
    lines += ["", "A lesion counts only when every image of it qualifies (the team's O2 definition).", "",
              f"**What it means.** Without age and body site, {blank['lower_than_recorded']} of {res['n_images']:,} images "
              "get a less urgent recommendation and none gets a more urgent one. The statement \"a missing age or site "
              "never lowers urgency\" is true only against the image evidence alone, not against the same case with the "
              "fields filled in. The review screen now says so beside the result. The rules are unchanged.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, default=PREDICTIONS)
    args = ap.parse_args(argv)
    res = run(args.predictions)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "blank_context.json").write_text(json.dumps(res, indent=2) + "\n")
    (args.out / "README.md").write_text(report(res))
    print(report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
