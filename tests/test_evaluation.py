"""DERM-32: seal on the test split, counting rules and the prediction stage (no real test data is used)."""
import json

import numpy as np
import pandas as pd
import pytest

from evaluation import guard
from evaluation.guard import CONFIRM_PHRASE, SealedTestError, check_test_authorised, claim_run, split_rows
from evaluation.predict import predict_one
from evaluation.score import ScoringError, assemble, flags, o1, o2, predictions_o1
from reasoning.fuzzy import CLASSES

DEFINITION = json.loads(guard.O2_DEFINITION.read_text())


# --- the seal ---------------------------------------------------------------------------------------

def make_sealed_setup(tmp_path, protocol_status="APPROVED", o2_status="APPROVED"):
    protocol = tmp_path / "test-protocol.md"
    protocol.write_text(f"# Protocol\n\n**Status: {protocol_status}.**\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    o2_def = tmp_path / "o2.json"
    o2_def.write_text(json.dumps({"status": o2_status}))
    approval = tmp_path / "APPROVAL.json"
    approval.write_text(json.dumps({
        "approved_by": "A. Lead", "role": "project lead", "date": "2027-01-04",
        "protocol_sha256": guard.sha256_file(protocol), "manifest_sha256": guard.sha256_file(manifest),
        "o2_definition_sha256": guard.sha256_file(o2_def)}))
    return {"protocol": protocol, "approval": approval, "manifest": manifest, "o2_definition": o2_def}


def test_repository_state_refuses_the_test_split():
    # the real repository: the protocol is a DRAFT and there is no approval record
    with pytest.raises(SealedTestError) as e:
        check_test_authorised(CONFIRM_PHRASE)
    assert "is not marked '**Status: APPROVED' on its status line" in str(e.value)  # the protocol condition itself
    assert "no approval record" in str(e.value)


def test_status_quoted_in_the_body_does_not_count(tmp_path):
    """Abdelrahman's finding on #26: the draft quotes '**Status: APPROVED' in its instructions."""
    from evaluation.guard import protocol_status
    draft = "# Protocol\n\n**Status: DRAFT for approval.**\n\n3. Change the status line to `**Status: APPROVED` first.\n"
    assert protocol_status(draft) == "DRAFT"
    assert protocol_status(guard.PROTOCOL.read_text()) == "DRAFT"
    paths = make_sealed_setup(tmp_path)
    paths["protocol"].write_text(draft)
    rec = json.loads(paths["approval"].read_text())
    paths["approval"].write_text(json.dumps(rec | {"protocol_sha256": guard.sha256_file(paths["protocol"])}))
    with pytest.raises(SealedTestError, match="status line"):
        check_test_authorised(CONFIRM_PHRASE, **paths)


def test_seal_checked_before_splits_file_is_opened(tmp_path):
    # a path that does not exist: a FileNotFoundError would mean the file was opened first
    with pytest.raises(SealedTestError):
        split_rows("test", tmp_path / "no_such_splits.csv", confirm=CONFIRM_PHRASE)


@pytest.mark.parametrize("change", ["phrase", "draft", "proposed_o2", "edited_manifest", "wrong_role", "no_record"])
def test_each_missing_condition_refuses(tmp_path, change):
    paths = make_sealed_setup(tmp_path, protocol_status="DRAFT" if change == "draft" else "APPROVED",
                              o2_status="PROPOSED" if change == "proposed_o2" else "APPROVED")
    if change == "proposed_o2":  # re-hash so only the status is wrong
        rec = json.loads(paths["approval"].read_text())
        rec["o2_definition_sha256"] = guard.sha256_file(paths["o2_definition"])
        paths["approval"].write_text(json.dumps(rec))
    if change == "edited_manifest":
        paths["manifest"].write_text('{"edited": true}')
    if change == "wrong_role":
        rec = json.loads(paths["approval"].read_text())
        paths["approval"].write_text(json.dumps(rec | {"role": "student"}))
    if change == "no_record":
        paths["approval"].unlink()
    with pytest.raises(SealedTestError):
        check_test_authorised(None if change == "phrase" else CONFIRM_PHRASE, **paths)


def test_full_approval_passes_and_runs_only_once(tmp_path):
    paths = make_sealed_setup(tmp_path)
    assert check_test_authorised(CONFIRM_PHRASE, **paths)["role"] == "project lead"
    claim_run(tmp_path / "run", "score")
    with pytest.raises(SealedTestError):
        claim_run(tmp_path / "run", "score")


def test_validation_rows_only(tmp_path):
    splits = tmp_path / "splits.csv"
    splits.write_text("image_id,lesion_id,dx,split\na,L1,mel,val\nb,L2,nv,test\nc,L3,nv,train\n")
    assert [r["image_id"] for r in split_rows("val", splits)] == ["a"]
    with pytest.raises(ValueError):
        split_rows("train", splits)


# --- counting ---------------------------------------------------------------------------------------

def probs(mel=0.0, nv=0.0, bcc=0.0):
    p = {c: 0.0 for c in CLASSES} | {"mel": mel, "nv": nv, "bcc": bcc}
    rest = 1 - sum(p.values())
    p["bkl"] += rest
    return {f"p_{c}": v for c, v in p.items()}


@pytest.fixture
def toy():
    truth = pd.DataFrame({
        "image_id": ["m1a", "m1b", "m2", "m3", "b1", "n1", "n2"],
        "lesion_id": ["L1", "L1", "L2", "L3", "L4", "L5", "L5"],
        "dx": ["mel", "mel", "mel", "mel", "bcc", "nv", "nv"]})
    pred = pd.DataFrame([
        {"image_id": "m1a", "urgency": "urgent", **probs(mel=0.9, nv=0.1)},
        {"image_id": "m1b", "urgency": "routine", **probs(mel=0.4, nv=0.6)},   # L1: one of two urgent
        {"image_id": "m2", "status": "cannot_assess", "urgency": "cannot_assess"},  # refused melanoma
        # m3 has no row at all: missing
        {"image_id": "b1", "urgency": "routine", **probs(bcc=0.7, nv=0.3)},
        {"image_id": "n1", "urgency": "urgent", **probs(mel=0.6, nv=0.4)},
        {"image_id": "n2", "urgency": "monitor", **probs(nv=0.9, mel=0.1)}])
    pred["status"] = pred["status"].fillna("assessed")
    return truth, pred


def test_every_image_stays_in_the_denominator(toy):
    df = assemble(*toy)
    assert len(df) == 7
    assert df.set_index("image_id").loc["m3", "status"] == "missing"


def test_lesion_any_versus_all_and_refusal_rules(toy):
    res = o2(assemble(*toy), DEFINITION)
    mel = res["melanoma_urgent"]
    assert (mel["image"]["k"], mel["image"]["n"]) == (1, 4)          # only m1a; refused and missing not urgent
    assert (mel["lesion_any_image"]["k"], mel["lesion_any_image"]["n"]) == (1, 3)  # L1
    assert mel["lesion_all_images"]["k"] == 0                          # L1 has a routine image
    mal = res["malignant_referred"]
    assert (mal["image"]["k"], mal["image"]["n"]) == (4, 5)           # m1a, m1b, m2 (refused = referred), b1
    assert (mal["lesion_all_images"]["k"], mal["lesion_all_images"]["n"]) == (3, 4)  # L3 is missing
    assert mel["primary_definition_status"] == "APPROVED"
    assert mel["refused_images"] == 1 and mel["refused_images_counted_as_urgent"] == 0   # m2 refused: never urgent
    assert mal["refused_images"] == 1 and mal["refused_images_counted_as_referred"] == 1  # but referred
    assert mal["assessed_images_only"]["n"] == 3                                          # m1a, m1b, b1
    assert res["benign_urgent"]["lesion_any_image"]["k"] == 1 and res["benign_urgent"]["lesion_all_images"]["k"] == 0


def test_refused_and_missing_images_are_never_correct(toy):
    df = assemble(*toy)
    pred = predictions_o1(df, mel_threshold=0.5)
    assert pred[df.index[df["status"] != "assessed"]].tolist() == [-1, -1]
    r = o1(df, 0.5, n_boot=50)
    assert r["mel_recall"]["n"] == 4 and r["mel_recall"]["k"] == 1


@pytest.mark.parametrize("defect", ["duplicate", "foreign", "bad_probs", "dx_clash"])
def test_pipeline_defects_stop_the_run(toy, defect):
    truth, pred = toy
    if defect == "duplicate":
        pred = pd.concat([pred, pred.iloc[[0]]])
    if defect == "foreign":
        pred = pd.concat([pred, pred.iloc[[0]].assign(image_id="not_in_split")])
    if defect == "bad_probs":
        pred.loc[0, "p_mel"] = 1.5
    if defect == "dx_clash":
        pred["dx"] = "nv"
    with pytest.raises(ScoringError):
        assemble(truth, pred)


def test_flags_follow_the_definition_file(toy):
    df = assemble(*toy)
    f = flags(df, DEFINITION).set_index(df["image_id"])
    assert not f.loc["m2", "urgent"] and f.loc["m2", "referred"]
    assert not f.loc["m3", "urgent"] and not f.loc["m3", "referred"]


# --- prediction stage -------------------------------------------------------------------------------

class FakeEngine:
    version = "test"

    def assess(self, c1, age=None, site=None):
        if not c1.get("in_distribution", True):
            return {"urgency": "cannot_assess", "score": None, "fired_rules": []}
        return {"urgency": "urgent", "score": 80.0, "fired_rules": [{"id": "R1"}]}


class FlakyPredictor:
    def __init__(self, failures, c1=None):
        self.failures, self.calls = failures, 0
        self.out = c1 or {"probs": {c: (1.0 if c == "mel" else 0.0) for c in CLASSES}, "in_distribution": True}

    def c1(self, data):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("transient")
        return self.out


def run_one(predictor, decode=lambda b: None, read=lambda i: b"x"):
    return predict_one("img", read, decode, predictor, FakeEngine(), {"age": 50.0, "localization": "back"})


def test_one_retry_then_assessed():
    assert run_one(FlakyPredictor(1))["status"] == "assessed"


def test_two_failures_are_a_technical_failure_with_the_error_kept():
    row = run_one(FlakyPredictor(2))
    assert row["status"] == "technical_failure" and "transient" in row["error"]


def test_undecodable_bytes_are_invalid_input():
    def bad(_):
        raise ValueError("not an image")
    assert run_one(FlakyPredictor(0), decode=bad)["status"] == "invalid_input"


def test_gate_refusal_is_cannot_assess():
    row = run_one(FlakyPredictor(0, {"in_distribution": False, "ood_reason": "blurry", "probs": None}))
    assert row["status"] == "cannot_assess" and row["ood_reason"] == "blurry"


def test_invalid_probabilities_are_a_technical_failure():
    bad = {"probs": {c: 0.5 for c in CLASSES}, "in_distribution": True}
    assert run_one(FlakyPredictor(0, bad))["status"] == "technical_failure"


def test_dry_run_numbers_match_committed_validation_results():
    """The committed dry-run output must reproduce DERM-26 (O1) and DERM-15/27 (O2) validation figures."""
    m = json.loads((guard.ROOT / "results" / "derm32_dry_run" / "metrics.json").read_text())
    assert m["meta"]["split"] == "val"
    assert m["o1"]["mel_recall"]["k"] == 133 and m["o1"]["balanced_accuracy"] == pytest.approx(0.7939, abs=1e-4)
    o2r = m["o2"]
    assert m["meta"]["rules_version"] == "fuzzy-v0.2"  # the active rules since #31
    assert (o2r["melanoma_urgent"]["image"]["k"], o2r["malignant_referred"]["image"]["k"]) == (148, 281)
    assert (o2r["melanoma_urgent"]["lesion_all_images"]["k"], o2r["malignant_referred"]["lesion_all_images"]["k"]) \
        == (79, 165)
    assert o2r["benign_urgent"]["image"]["k"] == 238
    assert np.isclose(m["o5_calibration"]["ece_top_label_15_bins"], 0.0306, atol=1e-3)


# --- refused images: specialist referral, never an urgent melanoma (project lead, 18 Dec) ----------

def _one_lesion(statuses_urgencies, dx="mel"):
    truth = pd.DataFrame({"image_id": [f"i{k}" for k in range(len(statuses_urgencies))],
                          "lesion_id": "L1", "dx": dx})
    rows = []
    for k, (status, urgency) in enumerate(statuses_urgencies):
        row = {"image_id": f"i{k}", "status": status, "urgency": urgency}
        if status == "assessed":
            row |= probs(mel=0.9, nv=0.1)
        rows.append(row)
    return assemble(truth, pd.DataFrame(rows))


def test_refused_melanoma_is_referred_but_never_an_urgent_melanoma():
    res = o2(_one_lesion([("cannot_assess", "cannot_assess")]), DEFINITION)
    mel, mal = res["melanoma_urgent"], res["malignant_referred"]
    for level in ("image", "lesion_any_image", "lesion_all_images"):
        assert mel[level]["k"] == 0, level        # never an urgent melanoma
        assert mal[level]["k"] == 1, level        # but a specialist referral
    assert mel["refused_images_counted_as_urgent"] == 0 and mal["refused_images_counted_as_referred"] == 1


def test_a_refused_image_breaks_an_all_images_urgent_lesion():
    """Lesion with one urgent image and one refused image: referred, but not 'every image urgent'."""
    res = o2(_one_lesion([("assessed", "urgent"), ("cannot_assess", "cannot_assess")]), DEFINITION)
    assert res["melanoma_urgent"]["lesion_all_images"]["k"] == 0
    assert res["melanoma_urgent"]["lesion_any_image"]["k"] == 1
    assert res["malignant_referred"]["lesion_all_images"]["k"] == 1


def test_refused_image_is_never_a_correct_melanoma_prediction():
    df = _one_lesion([("cannot_assess", "cannot_assess")])
    assert predictions_o1(df, mel_threshold=0.0).tolist() == [-1]


def test_referral_rule_matches_what_the_app_tells_the_gp():
    """Counting a refusal as 'referred' is only valid while gate G1 and the screen send it for specialist review."""
    from reasoning.fuzzy import TriageEngine
    engine = TriageEngine()
    c2 = engine.assess({**{f"p_{c}": 1 / 7 for c in CLASSES}, "in_distribution": False})
    assert c2["urgency"] == "cannot_assess"
    assert "specialist review" in c2["fired_rules"][0]["explanation"].lower()
    app_js = (guard.ROOT / "app" / "static" / "app.js").read_text()
    assert 'cannot_assess: "Cannot assess this image. Refer for specialist review."' in app_js
    assert DEFINITION["outcomes"]["cannot_assess"] == DEFINITION["outcomes"]["cannot_assess"] | {
        "urgent": False, "referred": True}
