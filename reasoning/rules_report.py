"""DERM-30: compare rule files on validation (image and lesion level) and check QR2 monotonicity on a fine grid.

    python -m reasoning.rules_report --rules reasoning/rules/rules_v1.json --rules reasoning/rules/rules_v2.json \
        --out results/derm30_rules_v2

Monotonicity: for every combination of other-malignant probability (6), uncertainty (5), age (9) and body site (9),
P(mel) is swept over 401 points; a combination fails if the urgency ever drops as P(mel) rises. Validation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reasoning.compare_baselines import load_validation
from reasoning.fuzzy import CATEGORY_ORDER, CLASSES, TriageEngine

VAL = Path(__file__).resolve().parents[1] / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"
RANK = {c: i for i, c in enumerate(CATEGORY_ORDER)}
OTHERS, UNCS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.45), (0.05, 0.3, 0.5, 0.7, 0.95)
AGES = (None, 20, 45, 55, 60, 65, 70, 75, 85)
SITES = ("unknown", "back", "face", "trunk", "lower extremity", "scalp", "acral", "neck", "ear")


def synthetic_c1(p_mel: float, p_other_malignant: float, uncertainty: float) -> dict:
    """C1 row with the given P(mel) and P(bcc) = p_other_malignant; the rest on nevus."""
    p = {c: 0.0 for c in CLASSES} | {"mel": p_mel, "bcc": p_other_malignant}
    p["nv"] = max(0.0, 1 - p_mel - p_other_malignant)
    return {f"p_{c}": v for c, v in p.items()} | {"p_malignant": p_mel + p_other_malignant, "entropy": uncertainty,
                                                  "in_distribution": True}


def non_monotone(engine: TriageEngine, points: int = 401) -> int:
    bad = 0
    for o in OTHERS:
        for u in UNCS:
            for age in AGES:
                for site in SITES:
                    r = [RANK[engine.assess(synthetic_c1(m, o, u), age=age, site=site)["urgency"]]
                         for m in np.linspace(0, 1 - o, points)]
                    bad += any(r[i] < r[i - 1] for i in range(1, len(r)))
    return bad


def validation_row(engine: TriageEngine, df: pd.DataFrame) -> dict:
    u = pd.Series([engine.assess(r, age=r.get("age"), site=r.get("localization"))["urgency"] for r in df.to_dict("records")])
    urg, ref, mel, mal, les = u == "urgent", u.isin(["urgent", "routine"]), df["is_mel"], df["is_malignant"], df["lesion_id"]
    ben = ~mal
    return {"mel_images_urgent": f"{urg[mel].sum()}/{mel.sum()}", "malignant_images_referred": f"{ref[mal].sum()}/{mal.sum()}",
            "benign_images_urgent": f"{urg[ben].sum()}/{ben.sum()}",
            "mel_lesions_all_images_urgent": f"{urg[mel].groupby(les[mel]).all().sum()}/{les[mel].nunique()}",
            "malignant_lesions_all_images_referred": f"{ref[mal].groupby(les[mal]).all().sum()}/{les[mal].nunique()}",
            "benign_lesions_any_image_urgent": f"{urg[ben].groupby(les[ben]).any().sum()}/{les[ben].nunique()}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rules", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    df = load_validation(VAL)
    rows = []
    for path in a.rules:
        e = TriageEngine(path)
        rows.append({"rules": e.version, "file": str(path)} | validation_row(e, df)
                    | {"non_monotone_combinations": f"{non_monotone(e)}/{len(OTHERS) * len(UNCS) * len(AGES) * len(SITES)}"})
    t = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "rules_comparison.csv", index=False)
    (a.out / "rules_comparison.json").write_text(json.dumps(rows, indent=2))
    print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
