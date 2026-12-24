"""The protocol's extra measures and the rehearsal check, on made-up tables and the committed validation outputs."""
import json

import numpy as np
import pandas as pd
import pytest

from evaluation import guard, measures
from evaluation.rehearsal import compare, text
from evaluation.score import PROB_COLS, assemble, coverage, missing_measures, o1, score
from reasoning.fuzzy import ACTIVE_RULES, CLASSES

VAL = guard.ROOT / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"
DEFINITION = json.loads(guard.O2_DEFINITION.read_text())


def table(rows):
    """rows: (lesion, dx, status, top class, its probability, urgency)."""
    truth = pd.DataFrame([(f"i{k}", r[0], r[1]) for k, r in enumerate(rows)], columns=["image_id", "lesion_id", "dx"])
    pred = []
    for k, (_, _, status, top, p, urgency) in enumerate(rows):
        row = {"image_id": f"i{k}", "status": status, "urgency": urgency, "age": 50.0, "sex": "male", "localization": "back"}
        if status == "assessed":
            row |= {c: (1 - p) / 6 for c in PROB_COLS} | {f"p_{top}": p}
        pred.append(row)
    return assemble(truth, pd.DataFrame(pred))


def test_confusion_f1_and_specificity_keep_refused_images_in_the_count():
    df = table([("a", "mel", "assessed", "mel", .9, "urgent"), ("b", "mel", "cannot_assess", None, 0, "cannot_assess"),
                ("c", "nv", "assessed", "nv", .9, "monitor"), ("d", "nv", "assessed", "mel", .8, "urgent"),
                ("e", "nv", "cannot_assess", None, 0, "cannot_assess")])
    r = o1(df, 0.5, n_boot=20)
    counts = np.array(r["confusion_matrix"]["counts"])
    assert counts.sum() == 5 and counts[:, -1].sum() == 2  # two images got no prediction
    assert r["f1"]["mel"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 1))  # one hit, one missed (refused), one false alarm
    assert (r["mel_specificity"]["k"], r["mel_specificity"]["n"]) == (1, 3)


def test_the_gate_is_applied_to_every_triage_method():
    df = table([("a", "mel", "assessed", "mel", .9, "urgent"), ("b", "nv", "cannot_assess", None, 0, "cannot_assess"),
                ("c", "nv", "assessed", "nv", .9, "monitor")])
    b = measures.triage_baselines(df, df["urgency"].eq("urgent"), n_boot=20, seed=0)
    for method in ("rules", "argmax", "threshold_matched", "threshold_from_validation"):
        assert b[method]["benign_urgent"] == [0, 2] and b[method]["melanoma_urgent"] == [1, 1], method


@pytest.mark.parametrize("ci, words", [([1.0, 9.0], "evidence of a difference"), ([-4.0, 4.0], "evidence within tolerance"),
                                       ([-9.0, 4.0], "inconclusive"), (None, "inconclusive")])
def test_gap_reading_uses_the_registered_words(ci, words):
    assert measures.reading(ci) == words


def test_refused_images_are_counted_overall_by_class_and_by_group():
    df = table([("a", "mel", "assessed", "mel", .9, "urgent"), ("b", "mel", "cannot_assess", None, 0, "cannot_assess"),
                ("c", "nv", "assessed", "nv", .9, "monitor"), ("d", "bcc", "technical_failure", None, 0, None)])
    c = coverage(df)
    assert c["by_status"] == {"assessed": 2, "cannot_assess": 1, "technical_failure": 1, "invalid_input": 0, "missing": 0}
    assert (c["refusal_rate"]["k"], c["refusal_rate"]["n"]) == (1, 4) and c["refusals_above_limit"]
    assert c["refusal_rate_by_class"]["mel"]["k"] == 1 and c["melanoma_refused_more_than_overall"]
    assert c["refusal_rate_by_subgroup"]["sex"]["male"]["k"] == 1


def test_missing_measures_are_named():
    assert "o5_subgroups" in missing_measures({}) and "o1.confusion_matrix" in missing_measures({})


@pytest.fixture(scope="module")
def offline():
    truth = pd.DataFrame(guard.split_rows("val"))
    return assemble(truth, pd.read_csv(VAL), ACTIVE_RULES)


@pytest.fixture(scope="module")
def result(offline):
    return score(offline, DEFINITION, 0.418356, n_boot=60)


def test_scorer_reproduces_the_committed_validation_figures(result):
    """Runs the scorer (the older dry-run test only read a saved file)."""
    assert missing_measures(result) == []
    assert result["o1"]["balanced_accuracy"] == 0.7939 and result["o1"]["mel_recall"]["k"] == 133
    assert result["o2"]["melanoma_urgent"]["lesion_all_images"]["k"] == 79
    assert result["o2"]["malignant_referred"]["lesion_all_images"]["k"] == 165
    assert result["o5_calibration"]["ece_top_label_15_bins"] == pytest.approx(0.0306, abs=1e-4)
    q = result["probability_quality"]
    assert q["ece_top_label_15_bins"]["value"] == pytest.approx(0.0306, abs=1e-4)
    assert q["ece_melanoma_one_vs_rest"]["value"] == pytest.approx(0.0981, abs=1e-4)  # not the same thing
    assert q["brier_seven_class"]["value"] == pytest.approx(0.2855, abs=1e-4)
    assert result["o2_baselines"]["threshold_from_validation"]["melanoma_urgent"] == [148, 166]


def test_subgroups_match_the_o5_review(result):
    saved = json.loads((guard.ROOT / "results" / "derm29_o5_review" / "O5_CHATGPT_REVIEW.json").read_text())
    text_ = json.dumps(saved)
    sex = result["o5_subgroups"]["sex"]["groups"]
    assert (sex["female"]["balanced_accuracy"], sex["male"]["balanced_accuracy"]) == pytest.approx((0.782, 0.804), abs=1e-3)
    assert str(sex["female"]["balanced_accuracy"]) in text_  # the same figure as the published review
    age = result["o5_subgroups"]["age_band"]
    assert age["groups"]["<30"]["balanced_accuracy"] is None and age["gaps"]["balanced_accuracy"]["pairs"] == []


# --- rehearsal ---------------------------------------------------------------------------------------------------

def live_copy(offline, refuse=32):
    live = offline.copy()
    ids = live.index[:refuse]
    live.loc[ids, ["status", "urgency"]] = "cannot_assess"
    return live


def outcome(live, offline, result, **run):
    return compare(live, offline, {"finished": True, "images": len(offline)} | run, result)


def test_a_clean_rehearsal_passes(offline, result):
    res = outcome(live_copy(offline), offline, result)
    assert res["passed"], res["checks"]
    assert len(res["refused_images"]) == 32 and "PASS" in text(res) and "does not approve" in text(res)


@pytest.mark.parametrize("fault, check", [
    ("31 refusals", "expected refusals"), ("failure", "no failures"), ("other urgency", "same recommendation for every assessed image"),
    ("other probabilities", "probabilities agree"), ("unfinished", "every image processed")])
def test_each_rehearsal_fault_fails(offline, result, fault, check):
    live, run = live_copy(offline, 31 if fault == "31 refusals" else 32), {}
    last = live.index[-1]
    if fault == "failure":
        live.loc[last, "status"] = "technical_failure"
    if fault == "other urgency":
        live.loc[last, "urgency"] = "urgent" if live.loc[last, "urgency"] != "urgent" else "monitor"
    if fault == "other probabilities":
        live.loc[last, "p_mel"] += 0.1
    if fault == "unfinished":
        run = {"finished": False}
    res = outcome(live, offline, result, **run)
    assert not res["passed"] and not res["checks"][check]["passed"]
