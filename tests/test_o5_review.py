"""O5 review export: subgroup edge cases (numpy/pandas only, synthetic data)."""
import math

import numpy as np
import pandas as pd
import pytest

from perception.labels import CLASSES
from perception.o5_review import Boot, age_band, evaluate, group_gaps, load, prop

MEL, NV = CLASSES.index("mel"), CLASSES.index("nv")


@pytest.mark.parametrize("age,band", [(0, "<30"), (29.9, "<30"), (30, "30-59"), (59, "30-59"), (60, "60+"),
                                      (85, "60+"), (None, "unknown"), (float("nan"), "unknown")])
def test_age_bands(age, band):
    assert age_band(age) == band


def _probs(pred):
    p = np.full((len(pred), len(CLASSES)), 0.01)
    p[np.arange(len(pred)), pred] = 1 - 0.01 * (len(CLASSES) - 1)
    return p


def test_ba_is_null_when_a_class_is_absent_or_small():
    y = np.array([MEL] * 3 + [NV] * 20)  # like the under-30 band: most classes absent
    pred = y.copy()
    res = evaluate(y, _probs(pred), pred, None, full=False)
    assert res["balanced_accuracy_7class"] is None
    assert "absent" in res["balanced_accuracy_7class_reason"] and "fewer than 5" in res["balanced_accuracy_7class_reason"]
    assert res["melanoma_sensitivity"]["value"] == 1.0 and res["melanoma_sensitivity"]["den"] == 3


def test_ba_reported_when_every_class_has_enough_images():
    y = np.repeat(np.arange(len(CLASSES)), 6)
    pred = y.copy()
    pred[0] = NV  # one error in the first class
    res = evaluate(y, _probs(pred), pred, Boot(np.arange(len(y)).astype(str), n_boot=50), full=True)
    assert res["balanced_accuracy_7class"] == pytest.approx(round((5 / 6 + 6) / 7, 4))
    assert res["per_class"][CLASSES[0]]["recall"] == pytest.approx(round(5 / 6, 4))
    assert len(res["balanced_accuracy_7class_ci95"]) == 2


def test_zero_denominator_gives_null_value():
    out = prop(0, 0)
    assert out["value"] is None and out["ci95"] is None


def test_gaps_skip_ineligible_groups_and_unknown():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(len(CLASSES)), 20)
    pred = np.where(rng.random(len(y)) < 0.8, y, NV)
    lesions = np.arange(len(y)).astype(str)
    half = len(y) // 2
    groups = {"a": (np.arange(0, len(y), 2), None), "b": (np.arange(1, len(y), 2), None),
              "unknown": (np.arange(5), None), "tiny": (np.array([0, 1, 2]), None)}
    groups = {g: (idx, Boot(lesions[idx], n_boot=30)) for g, (idx, _) in groups.items()}
    out = group_gaps(y, _probs(pred), pred, groups)
    ba = out["balanced_accuracy_7class"]
    assert ba["eligible_groups"] == ["a", "b"] and "tiny" in ba["excluded_groups"]
    assert "unknown" not in ba["eligible_groups"] + ba["excluded_groups"]
    assert [p["definition"] for p in ba["pairwise_signed"]] == ["a minus b"]
    assert "descriptive only" in ba["abs_range_note"] and "abs_range_ci95_points" in ba
    assert half > 0


def test_three_groups_get_every_pairwise_difference():
    y = np.repeat(np.arange(len(CLASSES)), 30)
    pred = y.copy()
    lesions = np.arange(len(y)).astype(str)
    groups = {g: (np.arange(i, len(y), 3), None) for i, g in enumerate("abc")}
    groups = {g: (idx, Boot(lesions[idx], n_boot=20)) for g, (idx, _) in groups.items()}
    ba = group_gaps(y, _probs(pred), pred, groups, lesions)["balanced_accuracy_7class"]
    assert [p["definition"] for p in ba["pairwise_signed"]] == ["a minus b", "a minus c", "b minus c"]


def test_small_melanoma_groups_are_flagged_and_lesion_level_counts_lesions():
    y = np.array([MEL, MEL, MEL, NV, NV])
    pred = np.array([MEL, NV, NV, NV, NV])
    lesions = np.array(["L1", "L1", "L2", "L3", "L4"])  # L1 has two images, one caught
    res = evaluate(y, _probs(pred), pred, None, full=False, lesions=lesions)
    assert "too small" in res["melanoma_count_flag"]
    assert res["melanoma_sensitivity"]["num"] == 1 and res["melanoma_sensitivity"]["den"] == 3
    lv = res["melanoma_sensitivity_lesion_level"]
    assert (lv["num"], lv["den"]) == (1, 2)
    assert "ece_melanoma_one_vs_rest_15bins" in res


def test_load_refuses_rows_outside_validation(tmp_path):
    pd.DataFrame({"image_id": ["x"], "lesion_id": ["l"], "dx": ["nv"], "split": ["test"]}).to_csv(
        tmp_path / "val_split_lesion_ids.csv", index=False)
    with pytest.raises(ValueError, match="non-validation"):
        load(tmp_path)


def test_nan_safe_rounding():
    assert prop(3, 3)["ci95"][1] == 1.0 and not math.isnan(prop(1, 2)["value"])


def test_difference_and_tolerance_are_separate_questions():
    y = np.repeat(np.arange(len(CLASSES)), 40)
    lesions = np.arange(len(y)).astype(str)
    rng = np.random.default_rng(3)
    pred = np.where(rng.random(len(y)) < 0.7, y, NV)
    groups = {g: (np.arange(i, len(y), 2), None) for i, g in enumerate("ab")}
    groups = {g: (idx, Boot(lesions[idx], n_boot=50)) for g, (idx, _) in groups.items()}
    out = group_gaps(y, _probs(pred), pred, groups, lesions)
    ba = out["balanced_accuracy_7class"]["pairwise_signed"][0]
    assert set(ba) >= {"ci_excludes_zero", "ci_within_tolerance"}
    if ba["ci_within_tolerance"]:  # inside +/-5 implies it cannot exclude 0 by more than 5 points
        assert -5 <= ba["ci95_points"][0] and ba["ci95_points"][1] <= 5
    # the tolerance applies to balanced accuracy only
    assert out["melanoma_sensitivity"].get("pairwise_signed", [{}])[0].get("ci_within_tolerance") is None
