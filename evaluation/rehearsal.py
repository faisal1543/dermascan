"""Did the validation rehearsal of the test run pass? (docs/test-protocol.md, section 2, step 3)

Compares the live run (`evaluation.predict --split val`, then `evaluation.score`) with the committed offline
validation outputs, and writes PASS or FAIL for each check. The live run has the out-of-scope gate and the offline
outputs do not. So the published figures cannot come out identical, and what must hold is this:
- every validation image was processed, with no technical failure and no undecodable file;
- the gate refused exactly the expected number of images (32, results/derm28_ood/report.json);
- every assessed image has the same recommendation as offline, and nearly the same probabilities;
- every promised measure is present.

    python -m evaluation.rehearsal --run results/derm32_rehearsal \\
        --offline results/derm53_calibration/val_predictions_resnet18-baseline-none.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.score import PROB_COLS, assemble, missing_measures, split_rows
from reasoning.fuzzy import ACTIVE_RULES

EXPECTED_REFUSALS = 32
MAX_PROB_DIFFERENCE = 0.02  # CPU against GPU rounding, and JPEG decoder versions


def compare(live: pd.DataFrame, offline: pd.DataFrame, run: dict, metrics: dict,
            expected_refusals: int = EXPECTED_REFUSALS) -> dict:
    """`live` and `offline` are assembled outcome tables (evaluation.score.assemble) of the same split."""
    m = live.merge(offline[["image_id", "urgency", *PROB_COLS]], on="image_id", suffixes=("", "_offline"))
    a = m[m["status"] == "assessed"]
    changed = a[a["urgency"] != a["urgency_offline"]]
    diff = np.abs(a[PROB_COLS].to_numpy(float) - a[[f"{c}_offline" for c in PROB_COLS]].to_numpy(float))
    refused = int((live["status"] == "cannot_assess").sum())
    failed = int(live["status"].isin(["technical_failure", "invalid_input", "missing"]).sum())
    gone = missing_measures(metrics)
    checks = {
        "every image processed": (bool(run.get("finished")) and run.get("images") == len(offline) == len(live),
                                  f"{run.get('images')} of {len(offline)}"),
        "no failures": (failed == 0, f"{failed} failed or missing"),
        "expected refusals": (refused == expected_refusals, f"{refused} refused, {expected_refusals} expected"),
        "same recommendation for every assessed image": (len(changed) == 0, f"{len(changed)} of {len(a)} differ"),
        "probabilities agree": (len(a) > 0 and float(diff.max()) <= MAX_PROB_DIFFERENCE,
                                f"largest difference {float(diff.max()) if len(a) else float('nan'):.4f}, "
                                f"limit {MAX_PROB_DIFFERENCE}"),
        "every promised measure present": (not gone, "all present" if not gone else f"missing {gone}")}
    return {"passed": all(ok for ok, _ in checks.values()),
            "checks": {k: {"passed": bool(ok), "detail": d} for k, (ok, d) in checks.items()},
            "changed_recommendations": changed[["image_id", "dx", "urgency_offline", "urgency"]].to_dict("records"),
            "refused_images": live.loc[live["status"] == "cannot_assess",
                                       [c for c in ("image_id", "lesion_id", "dx", "ood_reason", "ood_score")
                                        if c in live.columns]].to_dict("records")}


def text(res: dict) -> str:
    lines = [f"# Validation rehearsal of the test run: {'PASS' if res['passed'] else 'FAIL'}", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {k} | {'pass' if c['passed'] else '**FAIL**'} | {c['detail']} |" for k, c in res["checks"].items()]
    lines += ["", "A pass shows that the procedure works on validation data. It does not approve the test run: the team "
              "reviews this page first, and the project lead then approves in writing (protocol section 7)."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--offline", type=Path, required=True)
    ap.add_argument("--expected-refusals", type=int, default=EXPECTED_REFUSALS)
    a = ap.parse_args(argv)
    truth = pd.DataFrame(split_rows("val"))
    res = compare(assemble(truth, pd.read_csv(a.run / "val_outcomes.csv")),
                  assemble(truth, pd.read_csv(a.offline), ACTIVE_RULES),
                  json.loads((a.run / "val_predict_run.json").read_text(encoding="utf-8")),
                  json.loads((a.run / "metrics.json").read_text(encoding="utf-8")), a.expected_refusals)
    (a.run / "rehearsal.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (a.run / "REHEARSAL.md").write_text(text(res), encoding="utf-8")
    print(text(res))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
