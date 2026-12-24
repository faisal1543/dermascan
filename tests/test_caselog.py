"""DERM-16: the SQLite case log (contract C4), tested without FastAPI."""
from __future__ import annotations

import io
import json
import sqlite3

import pytest
from PIL import Image

from app.caselog import COLUMNS, CaseLog, main
from app.errors import ApiError
from app.service import AssessmentService


@pytest.fixture
def service(tmp_path):
    return AssessmentService(caselog=CaseLog(tmp_path / "caselog.db"))


def png(color=(180, 120, 90)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, "PNG")
    return buf.getvalue()


def code(fn, *args):
    with pytest.raises(ApiError) as info:
        fn(*args)
    return info.value.status, info.value.code


def other_than(urgency: str) -> str:
    return "monitor" if urgency != "monitor" else "urgent"


def test_table_has_the_c4_columns(service, tmp_path):
    service.assess(png(), clinician="dr-a")
    with sqlite3.connect(tmp_path / "caselog.db") as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(cases)")]
    assert tuple(cols) == COLUMNS


def test_assessment_is_logged_with_hash_not_image(service):
    out = service.assess(png(), age="70", site="face", clinician="dr-a")
    row = service.get_case(out["case_id"])
    assert row["image_sha256"] == out["_log"]["image_sha256"]
    assert row["age"] == 70 and row["site"] == "face"
    assert json.loads(row["probs_json"]) == out["c1"]["probs"]
    assert json.loads(row["fired_rules_json"]) == out["c2"]["fired_rules"]
    assert row["recommended_urgency"] == out["c2"]["urgency"]
    assert row["final_decision"] is None and row["decided_at"] is None
    assert row["created_at"].endswith("+00:00")


def test_confirm_override_and_once_only(service):
    out = service.assess(png(), clinician="dr-a")
    rec = out["c2"]["urgency"]
    other = other_than(rec)
    assert code(service.decide, out["case_id"], other, "  ", "dr-b") == (422, "override_reason_required")
    row = service.decide(out["case_id"], other, " Changed in size ", "dr-b")
    assert row["final_decision"] == other and row["override_reason"] == "Changed in size"
    assert row["clinician"] == "dr-b" and row["decided_at"]
    assert code(service.decide, out["case_id"], other, "again", "dr-b") == (409, "decision_already_recorded")


def test_confirming_the_recommendation_needs_no_reason(service):
    for color in range(0, 250, 10):  # find an assessable case
        out = service.assess(png((color, 50, 50)), clinician="dr-a")
        if out["c2"]["urgency"] != "cannot_assess":
            break
    row = service.decide(out["case_id"], out["c2"]["urgency"], None, "dr-a")
    assert row["override_reason"] is None


def test_bad_decisions(service):
    out = service.assess(png(), clinician="dr-a")
    assert code(service.decide, out["case_id"], "biopsy", "x", "dr-a") == (422, "invalid_decision")
    assert code(service.decide, out["case_id"], out["c2"]["urgency"], None, "") == (422, "invalid_clinician")
    assert code(service.get_case, "missing") == (404, "case_not_found")
    assert code(service.decide, "missing", "urgent", "x", "dr-a") == (404, "case_not_found")


def test_cannot_assess_always_needs_a_reason(tmp_path):
    log = CaseLog(tmp_path / "c.db")
    fake = {"case_id": "c1", "_log": {"image_sha256": "0" * 64, "age": None, "site": "unknown",
                                       "clinician": "dr-a"},
            "c1": {"probs": {}, "in_distribution": False, "model_version": "mock-cnn-v0"},
            "c2": {"urgency": "cannot_assess", "score": None, "fired_rules": [], "rules_version": "fuzzy-v0"}}
    log.insert(fake)
    assert code(log.decide, "c1", "routine", "", "dr-a") == (422, "override_reason_required")
    assert log.decide("c1", "routine", "Image too blurred to judge", "dr-a")["final_decision"] == "routine"


def test_importing_creates_no_file(tmp_path):
    CaseLog(tmp_path / "never.db")
    assert not (tmp_path / "never.db").exists()


def test_delete_command_needs_confirmation(service, tmp_path):
    service.assess(png(), clinician="dr-a")
    db = tmp_path / "caselog.db"
    assert main(["--db", str(db), "--delete"]) == 1 and db.exists()
    assert main(["--db", str(db), "--delete", "--yes"]) == 0 and not db.exists()


def test_assessor_kept_when_another_reviewer_decides(service):
    out = service.assess(png(), clinician="dr-a")
    other = other_than(out["c2"]["urgency"])
    row = service.decide(out["case_id"], other, "second opinion", "dr-b")
    assert row["assessed_by"] == "dr-a" and row["clinician"] == "dr-b"


def test_gate_outcome_is_logged(service):
    out = service.assess(png(), clinician="dr-a")
    row = service.caselog.get(out["case_id"])
    assert row["ood_reason"] == out["c1"].get("ood_reason")
    assert row["ood_score"] == out["c1"].get("ood_score")


def test_old_log_file_is_migrated(tmp_path):
    db = tmp_path / "old.db"
    old_cols = [c for c in COLUMNS if c not in ("assessed_by", "ood_reason", "ood_score")]
    with sqlite3.connect(db) as conn:
        conn.execute(f"CREATE TABLE cases ({', '.join(c + ' TEXT' for c in old_cols)})")
        conn.execute(f"INSERT INTO cases ({', '.join(old_cols)}) VALUES ({', '.join('?' * len(old_cols))})",
                     ["old-1"] + ["x"] * (len(old_cols) - 1))
    log = CaseLog(db)
    row = log.get("old-1")
    assert row["assessed_by"] is None and row["ood_reason"] is None


def test_concurrent_first_use_of_an_old_log_does_not_fail(tmp_path):
    """Two requests migrating the same pre-v1.2 file at once: the loser must not fail on 'duplicate column'."""
    import threading

    db = tmp_path / "old.db"
    old_cols = [c for c in COLUMNS if c not in ("assessed_by", "ood_reason", "ood_score")]
    with sqlite3.connect(db) as conn:
        conn.execute(f"CREATE TABLE cases ({', '.join(c + ' TEXT' for c in old_cols)})")
        conn.execute(f"INSERT INTO cases ({', '.join(old_cols)}) VALUES ({', '.join('?' * len(old_cols))})",
                     ["old-1"] + ["x"] * (len(old_cols) - 1))
    errors = []

    def use():
        try:
            CaseLog(db).get("old-1")
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=use) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


# --- N19: cases without a decision ------------------------------------------------------------------

def test_the_log_tool_counts_and_lists_undecided_cases(service, tmp_path, capsys):
    first = service.assess(png(), clinician="dr-a")
    second = service.assess(png((10, 20, 30)), clinician="dr-b")
    service.decide(first["case_id"], other_than(first["c2"]["urgency"]), "reason", "dr-a")
    db = str(tmp_path / "caselog.db")
    assert main(["--db", db]) == 0
    assert "2 cases, 1 without a decision" in capsys.readouterr().out
    assert main(["--db", db, "--undecided"]) == 0
    out = capsys.readouterr().out
    assert second["case_id"] in out and "assessed by dr-b" in out and first["case_id"] not in out


# --- R12: a model failure leaves a case, with nothing invented ----------------------------------------

@pytest.mark.parametrize("bad", ["raises", "nan", "wrong_sum"])
def test_a_model_failure_is_a_logged_cannot_assess_case(tmp_path, bad):
    class Broken:
        model_version = "cnn-test-v1"

        def c1(self, image, sha):
            if bad == "raises":
                raise RuntimeError("out of memory")
            p = float("nan") if bad == "nan" else 0.9
            return {"probs": {c: p for c in ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")}, "in_distribution": True,
                    "model_version": self.model_version}

    service = AssessmentService(caselog=CaseLog(tmp_path / "l.db"), perception=Broken())
    out = service.assess(png(), age="60", site="back", clinician="dr-a")
    assert out["c2"]["urgency"] == "cannot_assess" and out["c2"]["score"] is None
    row = service.get_case(out["case_id"])
    assert (row["probs_json"], row["ood_reason"], row["in_distribution"]) == ("{}", "model_error", 0)
    assert (row["model_version"], row["age"], row["site"]) == ("cnn-test-v1", 60, "back")
    assert code(service.decide, out["case_id"], "urgent", None, "dr-a") == (422, "override_reason_required")


def test_an_input_error_is_still_refused_without_a_case(service):
    assert code(lambda: service.assess(b"not an image", clinician="dr-a")) == (400, "invalid_image")
    assert service.caselog.count() == 0
