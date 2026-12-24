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


# ---------------------------------------------------------------- DERM-28 (Maged): OOD path and single-pass
from perception.ensemble import EnsemblePredictor  # noqa: E402


def test_load_spec_resolves_the_ood_file(tmp_path):
    import hashlib
    with pytest.raises(FileNotFoundError, match="gate file not found"):
        load_spec(write_spec(tmp_path, ood="ood-a.npz"))
    (tmp_path / "ood-a.npz").write_bytes(b"gate")
    with pytest.raises(ValueError, match="ood_sha256"):
        load_spec(write_spec(tmp_path, ood="ood-a.npz"))
    with pytest.raises(ValueError, match="does not match"):
        load_spec(write_spec(tmp_path, ood="ood-a.npz", ood_sha256="0" * 64))
    spec = load_spec(write_spec(tmp_path, ood="ood-a.npz", ood_sha256=hashlib.sha256(b"gate").hexdigest()))
    assert spec["ood"] == str(tmp_path / "ood-a.npz")
    assert "ood" not in load_spec(write_spec(tmp_path))


@pytest.mark.parametrize("members,tta,t_ens,ok", [(1, "none", 1.0, True), (1, "flip4", 1.0, False),
                                                  (2, "none", 1.0, False), (1, "none", 0.8, False)])
def test_single_pass_only_when_the_maths_reduces_to_one_softmax(members, tta, t_ens, ok):
    spec = {"tta": tta, "ensemble_temperature": t_ens}
    assert EnsemblePredictor._single_pass_ok(spec, [None] * members) is ok


class _FakeMember:
    def __init__(self):
        self.calls, self.temperature = 0, 1.0

    def c1(self, image, image_sha256, heatmap=True):
        self.calls += 1
        p = softmax(np.log(np.array([[.1, .1, .1, .1, .3, .2, .1]])), self.temperature)[0]
        return {"probs": dict(zip("abcdefg", p)), "heatmap_png_b64": "x", "in_distribution": True,
                "model_version": "member-v1"}


def test_single_pass_calls_the_model_once_with_the_spec_temperature():
    spec = {"model_version": "cnn-single-v1", "tta": "none", "ensemble_temperature": 1.0,
            "gradcam_member": "a", "members": [{"name": "a", "checkpoint": "a.pt", "temperature": 2.28}]}
    fake = _FakeMember()
    ens = object.__new__(EnsemblePredictor)  # skips __init__, which loads PyTorch checkpoints
    ens.spec, ens.model_version, ens.tta, ens.members, ens.gradcam = spec, spec["model_version"], "none", \
        [(spec["members"][0], fake)], fake
    ens._single = ens._single_pass_ok(spec, ens.members)
    fake.temperature = spec["members"][0]["temperature"]  # what __init__ does on the single path
    out = ens.c1(b"img", "abc")
    expected = combine([member_probs(softmax(np.log(np.array([[.1, .1, .1, .1, .3, .2, .1]])))[0:1], 2.28)], 1.0)
    assert fake.calls == 1
    assert np.allclose(list(out["probs"].values()), expected)
    assert out["model_version"] == "cnn-single-v1" and out["heatmap_source"] == "a"


def test_spec_checks_the_release_hash(tmp_path):
    import hashlib
    import json as _json

    import pytest as _pytest

    from perception.ensemble import load_spec
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    spec = {"model_version": "x", "tta": "none", "ensemble_temperature": 1.0,
            "members": [{"name": "m", "checkpoint": "m.pt", "temperature": 1.0, "sha256": good}]}
    (tmp_path / "s.json").write_text(_json.dumps(spec))
    assert load_spec(tmp_path / "s.json")["members"][0]["sha256"] == good
    spec["members"][0]["sha256"] = "0" * 64
    (tmp_path / "s.json").write_text(_json.dumps(spec))
    with _pytest.raises(ValueError, match="release hash"):
        load_spec(tmp_path / "s.json")


def test_served_spec_pins_the_release_weights():
    import json as _json
    from pathlib import Path as _Path
    root = _Path(__file__).resolve().parents[1] / "weights"
    spec = _json.loads((root / "single-resnet18-baseline-none.json").read_text())
    sums = dict(reversed(line.split()) for line in (root / "SHA256SUMS.txt").read_text().splitlines())
    assert spec["members"][0]["sha256"] == sums["resnet18-baseline.pt"]
    assert spec["mel_threshold_validation"] == 0.418356
