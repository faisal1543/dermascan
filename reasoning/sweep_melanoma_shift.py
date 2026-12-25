"""DERM-27 (proposal only): shift the melanoma membership terms together and score O2 on validation.

The rule structure is unchanged; only the three melanoma terms (low, medium, high) move by one shift, because
the served model's P(mel) runs high (ResNet-18: mean P(mel) 0.209 vs prevalence 0.110). The active rule file is
not modified: candidate rule files are written to --out for review.

    python -m reasoning.sweep_melanoma_shift \
        --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv \
        --out results/derm27_proposal

Validation only (load_validation refuses any other split). Also reports a cross-fit (pick the shift on half of
the lesions, score it on the other half) so the optimism of tuning and scoring on the same images is visible.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from reasoning.compare_baselines import (load_validation, fuzzy_triage, matched_threshold, paired_bootstrap,
                                         threshold_triage)
from reasoning.fuzzy import RULES_V1, TriageEngine

SHIFTS = (0.05, 0.025, 0.0, -0.025, -0.05, -0.075, -0.10, -0.125, -0.15)
O2_MEL, O2_MAL = 0.85, 0.95


def shifted_spec(base: dict, shift: float) -> dict:
    spec = copy.deepcopy(base)
    for term in spec["inputs"]["melanoma"]["terms"].values():
        term["params"] = [p if p in (0, 1) else round(min(1.0, max(0.0, p + shift)), 4) for p in term["params"]]
    spec["version"] = f"{base['version']}+mel{shift:+.3f}"
    spec["status"] = (f"CANDIDATE for DERM-27, not active. Melanoma terms shifted by {shift:+.3f} from "
                      f"{base['version']}; everything else unchanged.")
    return spec


def engine_for(spec: dict, tmp: Path) -> TriageEngine:
    tmp.write_text(json.dumps(spec))
    return TriageEngine(tmp)


def o2(urgency, df) -> dict:
    mel, mal, ben = df["is_mel"], df["is_malignant"], ~df["is_malignant"]
    return {"melanomas_urgent": [int((urgency[mel] == "urgent").sum()), int(mel.sum())],
            "melanomas_monitor": int((urgency[mel] == "monitor").sum()),
            "malignant_referred": [int(urgency[mal].isin(["urgent", "routine"]).sum()), int(mal.sum())],
            "benign_urgent": [int((urgency[ben] == "urgent").sum()), int(ben.sum())],
            "benign_referred": [int(urgency[ben].isin(["urgent", "routine"]).sum()), int(ben.sum())]}


def meets(r) -> bool:
    return (r["melanomas_urgent"][0] >= math.ceil(O2_MEL * r["melanomas_urgent"][1])
            and r["malignant_referred"][0] >= math.ceil(O2_MAL * r["malignant_referred"][1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    base = json.loads(RULES_V1.read_text())
    df = load_validation(a.predictions)
    tmp = a.out / "_tmp_rules.json"
    urg, rows = {}, {}
    for s in SHIFTS:
        spec = shifted_spec(base, s)
        u = fuzzy_triage(df, engine_for(spec, tmp))["urgency"]
        urg[s] = u
        r = o2(u, df)
        t = matched_threshold(df["p_mel_"], df["is_mel"], r["melanomas_urgent"][0])
        th = threshold_triage(df["p_mel_"], t)
        r["meets_o2_count_targets"] = meets(r)
        r["threshold_baseline_same_mel_recall"] = {"cutoff": round(t, 4), "benign_urgent": [
            int((th[~df["is_malignant"]] == "urgent").sum()), int((~df["is_malignant"]).sum())]}
        r["fuzzy_minus_threshold_benign_urgent"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in
                                                    paired_bootstrap(u == "urgent", th == "urgent", ~df["is_malignant"],
                                                                     df["lesion_id"]).items()}
        r["melanoma_terms"] = spec["inputs"]["melanoma"]["terms"]
        rows[f"{s:+.3f}"] = r
    tmp.unlink()
    # cross-fit: choose the smallest move meeting the targets (plus a margin) on one half, score the other half
    lesions = df["lesion_id"].unique()
    half_a = set(np.random.default_rng(42).permutation(lesions)[: len(lesions) // 2])
    in_a = df["lesion_id"].isin(half_a)
    crossfit = {}
    for label, need in (("target 85%", 0.85), ("target 85% + 3-point margin", 0.88)):
        crossfit[label] = []
        for tune, score in ((in_a, ~in_a), (~in_a, in_a)):
            def ok(s):
                u, d = urg[s][tune], df[tune]
                return ((u[d.is_mel] == "urgent").mean() >= need
                        and u[d.is_malignant].isin(["urgent", "routine"]).mean() >= O2_MAL)
            cands = [s for s in SHIFTS if ok(s)]
            pick = max(cands) if cands else None
            crossfit[label].append({"chosen_shift": pick, "held_out": o2(urg[pick][score], df[score]) if pick is not None else None})
    out = {"predictions": str(a.predictions), "base_rules": base["version"], "o2_targets": {"melanomas_urgent": O2_MEL,
           "malignant_referred": O2_MAL}, "sweep": rows, "crossfit": crossfit,
           "note": "Validation only; the active rule file is unchanged. Shifts move the three melanoma terms together."}
    (a.out / "sweep.json").write_text(json.dumps(out, indent=1))
    for s in (-0.05, -0.075):
        (a.out / f"rules_candidate_mel{s:+.3f}.json").write_text(json.dumps(shifted_spec(base, s), indent=2))
    for k, r in rows.items():
        print(k, r["melanomas_urgent"], r["malignant_referred"], r["benign_urgent"], r["meets_o2_count_targets"],
              r["fuzzy_minus_threshold_benign_urgent"]["diff"], r["fuzzy_minus_threshold_benign_urgent"]["ci_low"],
              r["fuzzy_minus_threshold_benign_urgent"]["ci_high"])
    print(json.dumps(crossfit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
