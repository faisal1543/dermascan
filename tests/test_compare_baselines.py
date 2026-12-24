"""DERM-15: triage comparison on validation (baselines, threshold matching, statistics, data guards)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reasoning.compare_baselines import (
    DEFAULT_PREDICTIONS, argmax_triage, load_validation, matched_threshold, paired_bootstrap, rate, run,
    summarise, threshold_triage,
)


def toy(n_mel=10, n_bcc=5, n_nv=20, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dx = ["mel"] * n_mel + ["bcc"] * n_bcc + ["nv"] * n_nv
    p_mel = np.r_[rng.uniform(0.3, 0.9, n_mel), rng.uniform(0, 0.1, n_bcc), rng.uniform(0, 0.4, n_nv)]
    return pd.DataFrame({"dx": dx, "p_mel_": p_mel, "lesion_id": [f"L{i // 2}" for i in range(len(dx))],
                         "top_class": np.where(p_mel > 0.5, "mel", np.where(np.array(dx) == "bcc", "bcc", "nv")),
                         "is_mel": np.array(dx) == "mel", "is_malignant": np.isin(dx, ["mel", "bcc", "akiec"])})


def test_argmax_baseline_is_urgent_only_for_malignant_top_class():
    df = pd.DataFrame({"top_class": ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"]})
    assert argmax_triage(df).tolist() == ["urgent"] * 3 + ["monitor"] * 4


def test_threshold_baseline_has_two_levels():
    out = threshold_triage(pd.Series([0.1, 0.5, 0.49]), 0.5)
    assert out.tolist() == ["monitor", "urgent", "monitor"]


def test_matched_threshold_gives_requested_melanoma_recall():
    df = toy()
    for k in (1, 5, 10):
        t = matched_threshold(df["p_mel_"], df["is_mel"], k)
        got = int(((df["p_mel_"] >= t) & df["is_mel"]).sum())
        assert got >= k
        assert t == df.loc[df["is_mel"], "p_mel_"].sort_values(ascending=False).iloc[k - 1]
    with pytest.raises(ValueError):
        matched_threshold(df["p_mel_"], df["is_mel"], 11)


def test_summarise_counts_and_wilson():
    df = toy()
    urgency = pd.Series(np.where(df["is_mel"], "urgent", np.where(df["dx"] == "bcc", "routine", "monitor")))
    s = summarise(urgency, df)
    assert s["melanoma_urgent"]["k"] == 10 and s["melanoma_urgent"]["rate"] == 1.0
    assert s["malignant_referred"]["rate"] == 1.0 and s["malignant_urgent"]["k"] == 10
    assert s["benign_urgent"]["k"] == 0 and s["benign_urgent"]["ci_low"] == 0.0
    assert 0 < s["benign_urgent"]["ci_high"] < 0.2
    assert rate(pd.Series([True, False]), pd.Series([True, True]))["rate"] == 0.5


def test_paired_bootstrap_sign_and_zero():
    df = toy()
    mask = ~df["is_malignant"]
    a = pd.Series(False, index=df.index)
    b = mask.copy()  # b sends every benign case urgent
    p = paired_bootstrap(a, b, mask, df["lesion_id"], n_boot=500)
    assert p["diff"] == -1.0 and p["ci_high"] <= -1.0 + 1e-9
    same = paired_bootstrap(a, a, mask, df["lesion_id"], n_boot=200)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0


def test_refuses_test_rows(tmp_path):
    """Ground rule 2: the comparison reads validation images only."""
    # A made-up split file: no identifier of a sealed row is used.
    some = pd.read_csv(DEFAULT_PREDICTIONS).head(3)
    splits = tmp_path / "splits.csv"
    pd.DataFrame({"image_id": some["image_id"], "lesion_id": ["L1", "L2", "L3"], "dx": some["dx"],
                  "split": ["val", "val", "test"]}).to_csv(splits, index=False)
    path = tmp_path / "bad.csv"
    some.to_csv(path, index=False)
    with pytest.raises(ValueError, match="validation only"):
        load_validation(path, splits)


def test_refuses_incomplete_validation(tmp_path):
    path = tmp_path / "part.csv"
    pd.read_csv(DEFAULT_PREDICTIONS).head(100).to_csv(path, index=False)
    with pytest.raises(ValueError, match="all"):
        load_validation(path)


def test_real_validation_comparison_runs():
    """End to end on the committed DERM-14 validation outputs (no images needed)."""
    res = run()
    fz = res["summary"][next(iter(res["summary"]))]
    matched = res["summary"]["threshold @ fuzzy melanoma recall"]
    assert fz["melanoma_urgent"]["n"] == 166 and fz["benign_urgent"]["n"] == 1210
    assert matched["melanoma_urgent"]["k"] >= fz["melanoma_urgent"]["k"]  # equal melanoma recall
    assert set(res["fuzzy"]["urgency"]) <= {"urgent", "routine", "monitor"}
    assert res["df"]["lesion_id"].notna().all()
