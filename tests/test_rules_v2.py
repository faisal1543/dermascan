"""DERM-30: the active rule file fuzzy-v0.2 (DERM-27 Option B + monotone floor F3), validation only."""
import json
from pathlib import Path

import pandas as pd
import pytest

from reasoning.fuzzy import ACTIVE_RULES, RULES_V1, RULES_V2, TriageEngine

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"


def test_active_rules_are_v2():
    assert ACTIVE_RULES == RULES_V2 and TriageEngine().version == "fuzzy-v0.2"


def test_v2_changes_only_the_melanoma_terms_and_f3():
    v1, v2 = json.loads(RULES_V1.read_text()), json.loads(RULES_V2.read_text())
    assert {k for k in v1["inputs"] if v1["inputs"][k] != v2["inputs"][k]} == {"melanoma"}
    shift = lambda t: [round(p - 0.075, 4) if p not in (0, 1) else p for p in v1["inputs"]["melanoma"]["terms"][t]["params"]]
    for t in ("low", "medium", "high"):
        assert v2["inputs"]["melanoma"]["terms"][t]["params"] == shift(t), t
    med = v2["inputs"]["melanoma"]["terms"]["medium"]["params"]
    assert v2["inputs"]["melanoma"]["terms"]["medium_or_higher"]["params"] == [med[0], med[1], 1, 1]
    r1 = {r["id"]: r for r in v1["rules"]}
    r2 = {r["id"]: r for r in v2["rules"]}
    assert r1.keys() == r2.keys() and v1["output"] == v2["output"]
    # The words were revised on 24 Dec (tests/test_rule_wording.py); this test is about what the rules do.
    words = ("explanation", "source")
    changed = {k for k in r1 if {f: v for f, v in r1[k].items() if f not in words}
               != {f: v for f, v in r2[k].items() if f not in words}}
    assert changed == {"F3"} and r2["F3"]["if"] == [["melanoma", "medium_or_higher"], ["age", "older"]]


@pytest.mark.skipif(not VAL.exists(), reason="validation C1 CSV not present")
def test_o2_regression_on_validation():
    """Pins the validation O2 figures of the active rules (image level and lesion level, all images)."""
    from reasoning.compare_baselines import load_validation

    df = load_validation(VAL)
    e = TriageEngine()
    u = pd.Series([e.assess(r, age=r.get("age"), site=r.get("localization"))["urgency"] for r in df.to_dict("records")])
    urgent, referred = u == "urgent", u.isin(["urgent", "routine"])
    mel, mal = df["is_mel"], df["is_malignant"]
    assert (urgent[mel].sum(), referred[mal].sum(), urgent[~mal].sum()) == (148, 281, 238)
    assert urgent[mel].groupby(df["lesion_id"][mel]).all().sum() == 79
    assert referred[mal].groupby(df["lesion_id"][mal]).all().sum() == 165
