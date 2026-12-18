"""DERM-30 fallback: fuzzy-v0.1.1 = v0.1 + the monotone F3 safety fix only (no Option B). Validation only."""
import json
from pathlib import Path

import pandas as pd
import pytest

from reasoning.fuzzy import ACTIVE_RULES, RULES_V1, RULES_V1_1, TriageEngine

VAL = Path(__file__).resolve().parents[1] / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"


def test_active_rules_are_v1_1():
    assert ACTIVE_RULES == RULES_V1_1 and TriageEngine().version == "fuzzy-v0.1.1"


def test_only_f3_and_its_term_change():
    v1, v11 = json.loads(RULES_V1.read_text()), json.loads(RULES_V1_1.read_text())
    t1, t11 = v1["inputs"]["melanoma"]["terms"], v11["inputs"]["melanoma"]["terms"]
    assert {k: t11[k] for k in t1} == t1 and set(t11) - set(t1) == {"medium_or_higher"}
    assert {k: v for k, v in v1["inputs"].items() if k != "melanoma"} == \
        {k: v for k, v in v11["inputs"].items() if k != "melanoma"}
    r1, r11 = {r["id"]: r for r in v1["rules"]}, {r["id"]: r for r in v11["rules"]}
    assert {k for k in r1 if r1[k] != r11[k]} == {"F3"} and v1["output"] == v11["output"]


@pytest.mark.skipif(not VAL.exists(), reason="validation C1 CSV not present")
def test_o2_regression_on_validation():
    from reasoning.compare_baselines import load_validation

    df = load_validation(VAL)
    e = TriageEngine()
    u = pd.Series([e.assess(r, age=r.get("age"), site=r.get("localization"))["urgency"] for r in df.to_dict("records")])
    urgent, referred = u == "urgent", u.isin(["urgent", "routine"])
    mel, mal = df["is_mel"], df["is_malignant"]
    assert (urgent[mel].sum(), referred[mal].sum(), urgent[~mal].sum()) == (140, 281, 196)
    assert urgent[mel].groupby(df["lesion_id"][mel]).all().sum() == 75
    assert referred[mal].groupby(df["lesion_id"][mal]).all().sum() == 165
