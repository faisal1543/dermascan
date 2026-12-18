"""DERM-27 (proposal only): nested split-half evaluation of the melanoma-shift selection procedures.

For each of R repeats, the validation lesions are split in two halves, stratified by diagnosis
(StratifiedGroupKFold, 2 folds, grouped by lesion_id). In each fold the shift is SELECTED on the training half
only and SCORED on the held-out half:
  procedure A: smallest move whose training-half melanoma-urgent rate >= 85% and malignant referred >= 95%
  procedure B: smallest move whose training-half melanoma-urgent rate >= 89% (development target) and malignant >= 95%
For comparison only, the two FIXED shifts (-0.05, -0.075) are also scored on every held-out half; they were chosen on
the full validation set, so their held-out numbers are not independent of the choice.

Validation only: reasoning.compare_baselines.load_validation refuses any non-validation row, and the split file is
read without its diagnosis column. The active rule file is never modified.

    python -m reasoning.crossfit_shift --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv \
        --out results/derm27_proposal --repeats 50
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from reasoning.compare_baselines import fuzzy_triage, load_validation
from reasoning.fuzzy import RULES_V1, TriageEngine
from reasoning.sweep_melanoma_shift import SHIFTS, shifted_spec

PROCEDURES = {"A (target 85%)": 0.85, "B (development target 89%)": 0.89}
FIXED = (-0.05, -0.075)
O2_MAL = 0.95


def urgencies(df: pd.DataFrame) -> dict[float, pd.Series]:
    """Urgency of every validation image under every shift. The rules act on each image alone, so a subset's
    urgencies are the same whether the rules run on the subset or on the full set."""
    base = json.loads(RULES_V1.read_text())
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for s in SHIFTS:
            p = Path(d) / "r.json"
            p.write_text(json.dumps(shifted_spec(base, s)))
            out[s] = fuzzy_triage(df, TriageEngine(p))["urgency"]
    return out


def rates(u: pd.Series, d: pd.DataFrame) -> dict:
    mel, mal, ben = d["is_mel"], d["is_malignant"], ~d["is_malignant"]
    k = lambda m, ok: (int(ok[m].sum()), int(m.sum()))
    r = {"mel_urgent": k(mel, u == "urgent"), "mal_referred": k(mal, u.isin(["urgent", "routine"])),
         "ben_urgent": k(ben, u == "urgent"), "ben_referred": k(ben, u.isin(["urgent", "routine"]))}
    return {key: {"k": a, "n": b, "rate": round(a / b, 4) if b else None} for key, (a, b) in r.items()}


def select(urg, d, target: float):
    ok = [s for s in SHIFTS if (urg[s][d["is_mel"]] == "urgent").mean() >= target
          and urg[s][d["is_malignant"]].isin(["urgent", "routine"]).mean() >= O2_MAL]
    # the smallest move from the current rules (|shift|); equal moves keep the order of SHIFTS.
    # Corrected 18 Dec: the first version returned max(ok), the most positive qualifying shift, which is not the
    # smallest move whenever a loosening shift (+0.05) also qualified.
    return min(ok, key=lambda s: (abs(s), SHIFTS.index(s))) if ok else None


def summary(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return {"folds": 0}
    return {"folds": int(len(v)), "mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4),
            "min": round(float(v.min()), 4), "p2.5": round(float(np.percentile(v, 2.5)), 4),
            "median": round(float(np.median(v)), 4), "p97.5": round(float(np.percentile(v, 97.5)), 4),
            "max": round(float(v.max()), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=50)
    a = ap.parse_args(argv)
    df = load_validation(a.predictions)
    urg = urgencies(df)
    rows = []
    for rep in range(a.repeats):
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(sgkf.split(df, df["dx"], groups=df["lesion_id"])):
            dtr, dte = df.iloc[tr], df.iloc[te]
            utr = {s: u.iloc[tr] for s, u in urg.items()}
            for name, target in PROCEDURES.items():
                s = select(utr, dtr, target)
                rows.append({"repeat": rep, "fold": fold, "method": f"nested {name}", "shift": s,
                             **({k: v for k, v in rates(urg[s].iloc[te], dte).items()} if s is not None else {})})
            for s in FIXED:
                rows.append({"repeat": rep, "fold": fold, "method": f"fixed {s:+.3f} (chosen on full validation)",
                             "shift": s, **rates(urg[s].iloc[te], dte)})
    flat = []
    for r in rows:
        f = {"repeat": r["repeat"], "fold": r["fold"], "method": r["method"], "shift_chosen": r["shift"]}
        for key in ("mel_urgent", "mal_referred", "ben_urgent", "ben_referred"):
            if key in r:
                f |= {f"{key}_k": r[key]["k"], f"{key}_n": r[key]["n"], f"{key}_rate": r[key]["rate"]}
        flat.append(f)
    per_fold = pd.DataFrame(flat)
    per_fold.to_csv(a.out / "crossfit_folds.csv", index=False)
    result = {"design": {"repeats": a.repeats, "folds_per_repeat": 2, "held_out_evaluations_per_method": 2 * a.repeats,
                         "splitter": "StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=repeat), grouped by lesion_id, stratified by dx",
                         "shift_grid": list(SHIFTS), "o2_malignant_target": O2_MAL,
                         "validation_only": True}, "methods": {}}
    for m, g in per_fold.groupby("method", sort=False):
        res = {"shift_chosen_counts": {("none feasible on the training half" if pd.isna(k) else f"{k:+.3f}"): int(v)
                                       for k, v in g["shift_chosen"].value_counts(dropna=False).items()}}
        for key in ("mel_urgent", "mal_referred", "ben_urgent", "ben_referred"):
            res[key] = summary(g[f"{key}_rate"].tolist())
        res["held_out_folds_mel_urgent_below_85"] = int((g["mel_urgent_rate"] < 0.85).sum())
        res["held_out_folds_mal_referred_below_95"] = int((g["mal_referred_rate"] < 0.95).sum())
        res["melanomas_per_held_out_half"] = summary(g["mel_urgent_n"].tolist())
        result["methods"][m] = res
    (a.out / "crossfit_summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
