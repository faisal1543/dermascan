"""What would referring more cancers cost? Exploratory, validation only (audit N10).

    python -m reasoning.referral_tradeoff --out results/derm30_referral_tradeoff

O2 asks that 95% of malignant lesions are referred. The active rules reach 165 of 176. This moves the three malignancy
terms together, in a copy in memory, and counts the lesions referred and the benign images referred with them. The
active rule file is not changed, and no shift is proposed: the team decides whether the trade is worth it.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from evaluation.guard import ROOT, split_rows
from reasoning.fuzzy import ACTIVE_RULES, MALIGNANT, TriageEngine

PREDICTIONS = ROOT / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"
SHIFTS = (0.0, -0.025, -0.05, -0.075, -0.1, -0.1125, -0.125, -0.1375, -0.15)
TARGET = 0.95


def shifted_engine(shift: float) -> TriageEngine:
    spec = copy.deepcopy(json.loads(Path(ACTIVE_RULES).read_text()))
    for term in spec["inputs"]["malignancy"]["terms"].values():
        term["params"] = [p if p in (0, 1) else round(min(1.0, max(0.0, p + shift)), 4) for p in term["params"]]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rules.json"
        path.write_text(json.dumps(spec))
        return TriageEngine(path)


def load() -> list[dict]:
    lesion = {r["image_id"]: r["lesion_id"] for r in split_rows("val")}
    with open(PREDICTIONS, newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["image_id"] for r in rows} != set(lesion) or len(rows) != len(lesion):
        raise ValueError("the predictions are not exactly the validation images (Ground rule 2)")
    for r in rows:
        r["lesion_id"] = lesion[r["image_id"]]
        r["age_"] = float(r["age"]) if r["age"] and not math.isnan(float(r["age"])) else None
        r["c1"] = {k: float(v) for k, v in r.items() if k.startswith("p_") or k == "entropy"}
    return rows


def run(repeats: int = 50, seed: int = 42) -> dict:
    rows = load()
    urgency = {s: [e.assess(r["c1"], age=r["age_"], site=r["localization"])["urgency"] for r in rows]
               for s in SHIFTS for e in [shifted_engine(s)]}
    cancer = [r["dx"] in MALIGNANT for r in rows]
    out = {"n_images": len(rows), "rules_version": TriageEngine().version, "shifts": {}}
    lesions = sorted({r["lesion_id"] for r, c in zip(rows, cancer) if c})
    referred = {}  # shift -> one yes/no per malignant lesion: every image of it is referred (the team's O2 count)
    for s, us in urgency.items():
        ok = dict.fromkeys(lesions, True)
        for r, c, u in zip(rows, cancer, us):
            if c and u == "monitor":
                ok[r["lesion_id"]] = False
        referred[s] = np.array([ok[k] for k in lesions])
        benign = [u for u, c in zip(us, cancer) if not c]
        out["shifts"][f"{s:+.4f}"] = {
            "malignant_lesions_referred": [int(referred[s].sum()), len(lesions)],
            "benign_images_referred": [sum(u != "monitor" for u in benign), len(benign)],
            "benign_images_urgent": [sum(u == "urgent" for u in benign), len(benign)]}
    # choose the smallest move that reaches the target on half of the lesions, count it on the other half
    rng, now, chosen, none = np.random.default_rng(seed), [], [], 0
    for _ in range(repeats):
        order = rng.permutation(len(lesions))
        halves = order[: len(order) // 2], order[len(order) // 2:]
        for tune, score in (halves, halves[::-1]):
            pick = next((s for s in SHIFTS if referred[s][tune].mean() >= TARGET), None)
            none += pick is None
            now.append(referred[0.0][score].mean())
            chosen.append(referred[SHIFTS[-1] if pick is None else pick][score].mean())
    out["held_out_halves"] = {"halves": 2 * repeats, "no_shift_reached_target_on_tuning_half": none,
                              "active_mean": float(np.mean(now)), "chosen_mean": float(np.mean(chosen)),
                              "active_reach_target": int(sum(v >= TARGET for v in now)),
                              "chosen_reach_target": int(sum(v >= TARGET for v in chosen))}
    return out


def report(res: dict) -> str:
    def cell(p):
        return f"{p[0]:,}/{p[1]:,} ({100 * p[0] / p[1]:.1f}%)"

    h = res["held_out_halves"]
    lines = ["# Referring more cancers: what it would cost (exploratory, validation only)", "",
             f"Rules `{res['rules_version']}`, {res['n_images']:,} validation images, without the out-of-scope check. Rebuild: "
             "`python -m reasoning.referral_tradeoff --out results/derm30_referral_tradeoff`.", "",
             "**Nothing here is active or proposed.** The three malignancy terms are moved together in a copy; the rule file is "
             "unchanged.", "",
             "| Move of the malignancy terms | Malignant lesions referred (target 95%) | Benign images referred | Benign images urgent |",
             "|---|---|---|---|"]
    lines += [f"| {'none (active rules)' if float(s) == 0 else s.rstrip('0')} | {cell(v['malignant_lesions_referred'])} | "
              f"{cell(v['benign_images_referred'])} | {cell(v['benign_images_urgent'])} |" for s, v in res["shifts"].items()]
    lines += ["", "**What it means.** The shortfall on O2 is partly a choice. Moving the terms far enough reaches the target on "
              "these images, and many more benign lesions are then referred. It does not find the lesions the network is surest "
              "are benign.", "",
              "**How much would hold on new data?** The table chooses and counts on the same images, so it is optimistic. When "
              f"the move is chosen on half of the malignant lesions and counted on the other half ({h['halves']} halves), referral "
              f"goes from {100 * h['active_mean']:.1f}% to {100 * h['chosen_mean']:.1f}% on average, and halves that reach 95% go "
              f"from {h['active_reach_target']} to {h['chosen_reach_target']}. In {h['no_shift_reached_target_on_tuning_half']} "
              "halves no move reached the target, and the largest was used. The halves overlap, so these are not probabilities.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = run()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "referral_tradeoff.json").write_text(json.dumps(res, indent=2) + "\n")
    (a.out / "README.md").write_text(report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
