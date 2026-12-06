"""DERM-26: operating-point, bootstrap and selection logic (numpy only)."""
import numpy as np
import pytest

from perception.labels import CLASS_TO_INDEX
from perception.select_model import (grouped_bootstrap_diff, predict_with_threshold, select,
                                     tuned_mel_threshold)

MEL, NV = CLASS_TO_INDEX["mel"], CLASS_TO_INDEX["nv"]


def test_threshold_rule_switches_to_melanoma_and_else_best_other():
    probs = np.array([[0.0, 0.0, 0.1, 0.0, 0.3, 0.6, 0.0],   # mel 0.3 >= 0.25 -> mel
                      [0.0, 0.0, 0.1, 0.0, 0.2, 0.7, 0.0],   # below -> nv
                      [0.0, 0.0, 0.3, 0.0, 0.5, 0.2, 0.0]])  # argmax mel but below t=0.6 -> bkl
    assert list(predict_with_threshold(probs, 0.25)[:2]) == [MEL, NV]
    assert predict_with_threshold(probs, 0.6)[2] == CLASS_TO_INDEX["bkl"]


def test_tuned_threshold_is_largest_meeting_recall():
    p_mel = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1, 0.05])
    labels = np.array([MEL] * 5 + [NV] * 2)
    probs = np.zeros((7, 7))
    probs[:, MEL] = p_mel
    probs[:, NV] = 1 - p_mel
    t = tuned_mel_threshold(probs, labels, min_recall=0.8)  # need 4 of 5 melanomas
    assert t == pytest.approx(0.6)
    pred = predict_with_threshold(probs, t)
    assert (pred[labels == MEL] == MEL).mean() >= 0.8


def test_grouped_bootstrap_identical_predictions_give_zero():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 7, 300)
    groups = np.repeat(np.arange(150), 2)
    out = grouped_bootstrap_diff(labels, labels, labels, groups, n_boot=200)
    assert out["diff"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0 and out["groups"] == 150


def fake_run(labels, quality, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1, (len(labels), 7))
    logits[np.arange(len(labels)), labels] += quality
    return {"logits_none": logits, "logits_flip4": logits * 1.05, "logits_dihedral8": logits * 1.1,
            "label": labels, "image_id": np.array([f"i{i}" for i in range(len(labels))]),
            "lesion_id": np.array([f"l{i // 2}" for i in range(len(labels))]),
            "cpu_forward_s": 0.05, "cpu_overhead_s": 0.2}


def test_select_prefers_better_model_and_reports_bootstrap():
    labels = np.random.default_rng(1).integers(0, 7, 700)
    runs = {"resnet18-baseline": fake_run(labels, 1.0, 1), "strong": fake_run(labels, 3.0, 2),
            "weak": fake_run(labels, 0.3, 3)}
    result = select(runs, "resnet18-baseline", n_boot=200)
    winner = result["candidates"][result["winner"]]
    assert "strong" in winner["members"]
    assert winner["mel_recall"] >= 0.80
    boot = result["bootstrap"][result["winner"]]
    assert boot["ci_low"] > 0  # clearly better than the baseline
    assert "ensemble-all|dihedral8" in result["candidates"]
