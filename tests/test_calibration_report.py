"""DERM-53: calibration report maths (numpy only)."""
import numpy as np
import pytest

from perception.calibration import expected_calibration_error, softmax
from perception.calibration_report import (
    analyse, c1_frame, cross_fitted_probs, ensemble, fit_ensemble, lesion_halves)
from perception.ensemble import combine, member_probs


def fake_runs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 7, n)
    lesion = np.array([f"L{i // 2}" for i in range(n)])  # two images per lesion
    runs = {}
    for k, name in enumerate(["a", "b", "c"]):
        logits = rng.normal(0, 1, (n, 7))
        logits[np.arange(n), labels] += 2.0 + k  # informative, over-confident to different degrees
        runs[name] = {"logits_dihedral8": logits * (1.5 + k), "label": labels, "lesion_id": lesion,
                      "image_id": np.array([f"I{i}" for i in range(n)])}
    return runs, labels, lesion


def test_ensemble_matches_the_served_maths():
    runs, labels, _ = fake_runs()
    logits = [r["logits_dihedral8"] for r in runs.values()]
    mt, et = fit_ensemble(logits, labels)
    ours = ensemble(logits, mt, et)
    # perception.ensemble works per image from per-view softmax; with one "view" whose log is the logit,
    # member_probs reduces to softmax(logit / T)
    for i in (0, 17, 399):
        served = combine([member_probs(softmax(lg[i:i + 1]), t) for lg, t in zip(logits, mt)], et)
        np.testing.assert_allclose(ours[i], served, atol=1e-9)


def test_temperature_lowers_ece_on_overconfident_models():
    runs, labels, _ = fake_runs()
    logits = [r["logits_dihedral8"] for r in runs.values()]
    mt, et = fit_ensemble(logits, labels)
    before = expected_calibration_error(ensemble(logits, [1.0] * 3, 1.0), labels)
    after = expected_calibration_error(ensemble(logits, mt, et), labels)
    assert after < before


def test_lesion_halves_keep_lesions_together():
    _, _, lesion = fake_runs()
    a = lesion_halves(lesion)
    assert 0.4 < a.mean() < 0.6
    for lid in np.unique(lesion):
        assert len(set(a[lesion == lid])) == 1


def test_cross_fit_never_uses_the_scored_half():
    runs, labels, lesion = fake_runs()
    logits = [r["logits_dihedral8"] for r in runs.values()]
    a = lesion_halves(lesion)
    crossed = cross_fitted_probs(logits, labels, lesion)
    mt, et = fit_ensemble([lg[~a] for lg in logits], labels[~a])  # fitted on B, applied to A
    np.testing.assert_allclose(crossed[a], ensemble([lg[a] for lg in logits], mt, et))


def test_c1_frame_columns_and_sums():
    p = softmax(np.random.default_rng(1).normal(size=(5, 7)))
    df = c1_frame(p, [f"I{i}" for i in range(5)], "cnn-test-v1")
    assert list(df.columns[:2]) == ["image_id", "p_akiec"]
    assert np.allclose(df[[c for c in df.columns if c.startswith("p_") and c != "p_malignant"]].sum(1), 1)
    assert np.allclose(df["p_malignant"], df["p_mel"] + df["p_bcc"] + df["p_akiec"])
    assert ((df["entropy"] >= 0) & (df["entropy"] <= 1)).all()


def test_analyse_reports_both_stages():
    runs, _, _ = fake_runs()
    res = analyse(runs, {"ens": (["a", "b", "c"], "dihedral8"), "one": (["a"], "dihedral8")})
    c = res["candidates"]["ens"]
    assert c["ece_after"] < c["ece_before"]
    assert c["ece_after_ci"][0] <= c["ece_after"] <= c["ece_after_ci"][1] + 1e-9
    assert c["argmax_unchanged"]
    assert len(c["members"]) == 3 and all(m["temperature"] > 0 for m in c["members"])
    assert all(m["ece_after"] < 0.06 for m in c["members"])
    single = res["candidates"]["one"]
    assert single["ensemble_temperature"] == 1.0
    assert np.isclose(single["ece_after"], single["members"][0]["ece_after"])
    with pytest.raises(KeyError):
        analyse(runs, {"ens": (["a", "missing"], "dihedral8")})
