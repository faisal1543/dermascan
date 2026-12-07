"""DERM-28: ensemble maths matches the validation selection, and spec files are checked."""
import json

import numpy as np
import pytest

from perception.calibration import softmax
from perception.ensemble import combine, load_spec, member_probs, spec_from_selection


def test_member_probs_matches_selection_formula():
    rng = np.random.default_rng(0)
    view_logits = rng.normal(0, 2, (8, 7))
    vp = softmax(view_logits)
    # select_model: logits_dihedral8 = log(mean softmax over views); probs = softmax(that / T)
    expected = softmax(np.log(vp.mean(axis=0))[None, :], 1.7)[0]
    assert np.allclose(member_probs(vp, 1.7), expected)
    assert np.isclose(member_probs(vp, 1.7).sum(), 1.0)


def test_combine_is_mean_then_temperature_and_keeps_order():
    a = np.array([0.7, 0.1, 0.05, 0.05, 0.05, 0.03, 0.02])
    b = np.array([0.1, 0.6, 0.1, 0.05, 0.05, 0.05, 0.05])
    out = combine([a, b], 1.0)
    assert np.allclose(out, (a + b) / 2)
    sharp = combine([a, b], 0.5)
    assert sharp.argmax() == out.argmax() and sharp.max() > out.max()


def write_spec(tmp_path, **overrides):
    spec = {"model_version": "cnn-ensemble-test-v1", "tta": "dihedral8", "ensemble_temperature": 0.62,
            "members": [{"name": "a", "checkpoint": "a.pt", "temperature": 1.2},
                        {"name": "b", "checkpoint": "/abs/b.pt", "temperature": 1.5}]}
    spec.update(overrides)
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps(spec))
    return path


def test_load_spec_resolves_relative_paths_and_defaults_gradcam(tmp_path):
    spec = load_spec(write_spec(tmp_path))
    assert spec["members"][0]["checkpoint"] == str(tmp_path / "a.pt")
    assert spec["members"][1]["checkpoint"] == "/abs/b.pt"
    assert spec["gradcam_member"] == "a"


@pytest.mark.parametrize("bad", [{"tta": "rot3"}, {"members": []}, {"gradcam_member": "zzz"},
                                 {"members": [{"name": "a", "checkpoint": "a.pt"}]}])
def test_load_spec_rejects_bad_specs(tmp_path, bad):
    with pytest.raises(ValueError):
        load_spec(write_spec(tmp_path, **bad))


def test_spec_from_selection_uses_member_temperatures_and_best_member_for_gradcam():
    sel = {"winner": "ensemble-all|dihedral8", "candidates": {
        "ensemble-all|dihedral8": {"members": ["m1", "m2"], "tta": "dihedral8", "temperature": 0.62, "threshold": 0.32},
        "m1|dihedral8": {"temperature": 1.29, "balanced_accuracy": 0.78},
        "m2|dihedral8": {"temperature": 1.99, "balanced_accuracy": 0.79}}}
    spec = spec_from_selection(sel, sel["winner"], "weights")
    assert [m["temperature"] for m in spec["members"]] == [1.29, 1.99]
    assert spec["gradcam_member"] == "m2"
    assert spec["ensemble_temperature"] == 0.62 and spec["model_version"] == "cnn-ensemble-all-v1"
