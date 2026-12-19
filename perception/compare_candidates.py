"""DERM-26 follow-up: evidence for choosing the served model among the candidates that meet O6.

The DERM-26 selection (perception/select_model.py) picked ensemble-all, which the demo laptop runs in
19.9 s per case (results/derm28_timing/). This script re-runs the same selection on the same validation
logits and adds what the team needs to choose between the candidates that DO meet 3 s:

  - every candidate's numbers exactly as select_model scores them (threshold rule, temperature, ECE)
  - a paired, lesion-grouped bootstrap of the balanced-accuracy difference between each pair given
  - pre-registered rule 5 applied to the candidates listed as meeting the laptop budget

Numpy only; validation only (the eval files hold no test rows). Usage:

    python -m perception.compare_candidates --inputs results/derm26_selection/eval/*.npz \
        --candidate "convnext-small-288|none" --candidate "resnet18-baseline|none" \
        --laptop-seconds "convnext-small-288|none=1.06" --laptop-seconds "resnet18-baseline|none=0.21" \
        --out results/derm26_selection/served_candidates.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from perception.select_model import NEAR_TIE, grouped_bootstrap_diff, load_runs, select

CPU_BUDGET_S = 3.0


def apply_rule5(cands: dict, laptop_seconds: dict[str, float], budget: float = CPU_BUDGET_S,
                near_tie: float = NEAR_TIE) -> dict:
    """Rule 5 of select_model, restricted to candidates measured under the budget on the demo laptop.

    Highest BA wins; a candidate within `near_tie` BA of it that is faster is preferred; ties beyond that
    go to the simpler candidate (fewer members). Returns the eligible set, the near-tie set and the pick."""
    eligible = [k for k, s in laptop_seconds.items() if s < budget]
    if not eligible:
        return {"eligible": [], "near_tie": [], "pick": None}
    best = max(cands[k]["balanced_accuracy"] for k in eligible)
    near = [k for k in eligible if cands[k]["balanced_accuracy"] >= best - near_tie]
    pick = min(near, key=lambda k: (laptop_seconds[k], len(cands[k]["members"]), -cands[k]["balanced_accuracy"]))
    return {"eligible": sorted(eligible), "near_tie": sorted(near), "pick": pick,
            "best_ba_eligible": best}


def compare(runs: dict, candidates: list[str], laptop_seconds: dict[str, float], n_boot: int = 2000) -> dict:
    result = select(runs, "resnet18-baseline", n_boot=n_boot)
    cands = result["candidates"]
    missing = [c for c in candidates + list(laptop_seconds) if c not in cands]
    if missing:
        raise ValueError(f"unknown candidates: {missing}")
    any_run = next(iter(runs.values()))
    labels, groups = any_run["label"].astype(int), any_run["lesion_id"]
    pairs = {}
    for a, b in itertools.combinations(candidates, 2):
        pairs[f"{a} minus {b}"] = grouped_bootstrap_diff(labels, cands[a]["_pred"], cands[b]["_pred"], groups, n_boot)
    summary = {}
    for k in candidates:
        c = cands[k]
        summary[k] = {"balanced_accuracy": c["balanced_accuracy"], "mel_recall": c["mel_recall"],
                      "mel_precision": c["mel_precision"], "ece": c["ece"], "threshold": c["threshold"],
                      "temperature": c["temperature"], "members": c["members"], "tta": c["tta"],
                      "laptop_seconds": laptop_seconds.get(k),
                      "per_class_recall": {r["class"]: r["recall"] for r in c["per_class"]},
                      "per_class_n": {r["class"]: r["n"] for r in c["per_class"]}}
    return {"selection_winner": result["winner"], "candidates": summary, "paired_bootstrap": pairs,
            "rule5_on_laptop_budget": apply_rule5(cands, laptop_seconds), "n_boot": n_boot,
            "note": "Validation only. Rule 5 restricted to candidates measured under 3 s on the demo laptop."}


def _parse_seconds(items) -> dict[str, float]:
    out = {}
    for item in items or []:
        key, value = item.rsplit("=", 1)
        out[key] = float(value)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--candidate", action="append", required=True)
    ap.add_argument("--laptop-seconds", action="append", default=[], help='"name|tta=seconds"')
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    out = compare(load_runs(args.inputs), args.candidate, _parse_seconds(args.laptop_seconds), args.n_boot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ("rule5_on_laptop_budget", "paired_bootstrap")}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
