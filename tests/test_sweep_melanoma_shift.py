"""DERM-27 proposal tool: only the melanoma terms move, and the candidate stays a valid rule file."""
import json

from reasoning.fuzzy import RULES_V1, TriageEngine
from reasoning.sweep_melanoma_shift import shifted_spec


def test_only_melanoma_terms_move_and_ends_stay_fixed(tmp_path):
    base = json.loads(RULES_V1.read_text())
    spec = shifted_spec(base, -0.05)
    assert spec["inputs"]["melanoma"]["terms"]["high"]["params"] == [0.35, 0.55, 1, 1]
    assert spec["inputs"]["melanoma"]["terms"]["low"]["params"] == [0, 0, 0.05, 0.2]
    for name in ("malignancy", "uncertainty", "age", "site"):
        assert spec["inputs"][name] == base["inputs"][name]
    assert spec["rules"] == base["rules"] and spec["output"] == base["output"]
    assert "CANDIDATE" in spec["status"] and spec["version"] != base["version"]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(spec))
    TriageEngine(path)  # passes the rule-file validation


def test_active_rule_file_is_untouched():
    assert json.loads(RULES_V1.read_text())["version"] == "fuzzy-v0.1-draft"


def test_selection_uses_only_the_rows_it_is_given_and_reports_infeasible():
    import pandas as pd

    from reasoning.crossfit_shift import select
    d = pd.DataFrame({"is_mel": [True, True, False, False], "is_malignant": [True, True, False, False]})
    urg = {0.0: pd.Series(["routine", "urgent", "monitor", "monitor"]),
           -0.05: pd.Series(["urgent", "urgent", "urgent", "monitor"])}
    import reasoning.crossfit_shift as cf
    old = cf.SHIFTS
    cf.SHIFTS = (0.0, -0.05)
    try:
        assert select(urg, d, 0.85) == -0.05          # 0.0 catches only half the melanomas
        sub = d.iloc[1:2]  # on a subset where 0.0 is enough, the smaller move wins
        assert select({k: v.iloc[1:2] for k, v in urg.items()}, sub, 0.85) == 0.0
        assert select({0.0: pd.Series(["monitor"] * 4), -0.05: pd.Series(["monitor"] * 4)}, d, 0.85) is None
    finally:
        cf.SHIFTS = old
