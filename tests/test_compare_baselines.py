"""DERM-15: triage comparison on validation (baselines, threshold matching, statistics, data guards)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from reasoning.compare_baselines import (
    DEFAULT_PREDICTIONS, ROOT, agreement, argmax_triage, load_validation, matched_threshold, paired_bootstrap,
    plain_rules_urgency, rate, rematched_bootstrap, run, summarise, threshold_triage,
)
from reasoning.fuzzy import CLASSES, TriageEngine

CALIBRATED = ROOT / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"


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


# --- the comparison at equal melanoma recall (audit finding N5) ----------------------------------------

def test_rematched_point_estimate_equals_the_matched_threshold():
    df = toy(n_mel=30, n_bcc=10, n_nv=80)
    urgent = df["p_mel_"] > 0.35
    benign = ~df["is_malignant"]
    t = matched_threshold(df["p_mel_"], df["is_mel"], int((urgent & df["is_mel"]).sum()))
    expected = urgent[benign].mean() - (df["p_mel_"][benign] >= t).mean()
    got = rematched_bootstrap(urgent, df["p_mel_"], df["is_mel"], benign, df["lesion_id"], n_boot=50)
    assert got["diff"] == pytest.approx(expected)


def test_rematching_carries_the_uncertainty_of_the_melanoma_recall():
    """With few melanomas the matched threshold is uncertain. The fixed-threshold interval ignores that."""
    df = toy(n_mel=14, n_bcc=6, n_nv=600, seed=3)
    rng = np.random.default_rng(5)
    df["p_mel_"] = np.r_[rng.uniform(0.05, 0.95, 14), rng.uniform(0, 0.1, 6), rng.beta(1, 3, 600)]
    df["lesion_id"] = [f"L{i}" for i in range(len(df))]
    benign = ~df["is_malignant"]
    noise = pd.Series(rng.normal(0, 0.1, len(df)))
    urgent = (df["p_mel_"] + noise) > 0.4
    t = matched_threshold(df["p_mel_"], df["is_mel"], int((urgent & df["is_mel"]).sum()))
    fixed = paired_bootstrap(urgent, df["p_mel_"] >= t, benign, df["lesion_id"], n_boot=600)
    honest = rematched_bootstrap(urgent, df["p_mel_"], df["is_mel"], benign, df["lesion_id"], n_boot=600)
    assert honest["ci_high"] - honest["ci_low"] > 1.5 * (fixed["ci_high"] - fixed["ci_low"])


def test_a_threshold_rule_compared_with_itself_is_exactly_zero():
    """A method that IS a threshold at an observed melanoma value must tie with its matched threshold every time."""
    df = toy(n_mel=20, n_nv=100, seed=2)
    t = df.loc[df["is_mel"], "p_mel_"].min()  # every melanoma is urgent, so the matched cut-off is always >= t
    benign = pd.Series(False, index=df.index) | ~df["is_malignant"]
    p = rematched_bootstrap(df["p_mel_"] >= t, df["p_mel_"], df["is_mel"], benign, df["lesion_id"], n_boot=200)
    assert p["diff"] == 0 and p["ci_low"] >= 0


def test_refused_images_are_never_urgent_for_the_threshold_either():
    df = pd.DataFrame({"p": [0.9, 0.8, 0.7, 0.95], "mel": [True, True, False, False], "g": list("abcd")})
    urgent = pd.Series([True, True, False, False])
    ok = pd.Series([True, True, True, False])  # the benign image at 0.95 was refused by the gate
    free = rematched_bootstrap(urgent, df["p"], df["mel"], ~df["mel"], df["g"], n_boot=20)
    gated = rematched_bootstrap(urgent, df["p"], df["mel"], ~df["mel"], df["g"], n_boot=20, eligible=ok)
    assert free["diff"] == -0.5 and gated["diff"] == 0.0


@pytest.mark.skipif(not CALIBRATED.exists(), reason="validation C1 CSV not present")
def test_committed_comparison_is_reproduced_and_claims_no_advantage():
    res = run(CALIBRATED)
    p = res["paired"]["fuzzy - threshold (benign urgent, equal melanoma recall)"]
    saved = json.loads((ROOT / "results" / "derm30_baselines" / "paired.json").read_text())
    assert saved["rules_version"] == "fuzzy-v0.2" and saved["lesions"][f"fuzzy ({res['rules_version']})"] == {
        "melanoma_urgent": [79, 92], "malignant_referred": [165, 176]}
    for k in ("diff", "ci_low", "ci_high"):
        assert saved["paired"]["fuzzy - threshold (benign urgent, equal melanoma recall)"][k] == pytest.approx(p[k])
    assert p["ci_low"] < 0 < p["ci_high"]  # validation does not establish an advantage over the threshold


# --- the plain-rules baseline (audit finding N9) --------------------------------------------------------

def row(**probs):
    p = {f"p_{c}": 0.0 for c in CLASSES} | {f"p_{k}": v for k, v in probs.items()}
    return p | {"in_distribution": True}


def test_plain_rules_use_age_and_site_like_the_fuzzy_layer():
    e = TriageEngine()
    some_mel = row(mel=0.30, nv=0.70)
    assert plain_rules_urgency(e, some_mel, age=70) == "urgent"      # F3
    assert plain_rules_urgency(e, some_mel, age=40) == "routine"     # R2 only
    assert plain_rules_urgency(e, some_mel, age=None) == "routine"   # unknown age: no context rule
    bcc = row(bcc=0.95, nv=0.05)
    assert plain_rules_urgency(e, bcc, site="face") == "urgent"      # F4
    assert plain_rules_urgency(e, bcc, site="back") == "routine"     # R3
    assert plain_rules_urgency(e, row(nv=1.0)) == "monitor"
    assert plain_rules_urgency(e, row(nv=1.0) | {"in_distribution": False}) == "cannot_assess"


def test_agreement_counts_by_direction():
    df = pd.DataFrame({"is_mel": [True, False, False], "is_malignant": [True, True, False]})
    out = agreement(pd.Series(["urgent", "monitor", "routine"]), pd.Series(["routine", "routine", "routine"]), df)
    assert out["same"] == 1 and out["same_urgent_or_not"] == 2
    assert out["fuzzy_more_urgent"]["melanoma"] == 1 and out["fuzzy_less_urgent"]["other_malignant"] == 1


def test_refuses_test_rows(tmp_path):
    """Ground rule 2: the comparison reads validation images only."""
    splits = pd.read_csv("splits/splits.csv")
    test_ids = splits.loc[splits["split"] == "test", "image_id"].head(3)
    bad = pd.read_csv(DEFAULT_PREDICTIONS).head(3).assign(image_id=test_ids.to_numpy())
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="validation only"):
        load_validation(path)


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
