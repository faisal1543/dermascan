"""DERM-13 / DERM-16: the HTTP API (contract C3) and case log (C4). Runs in CI, where FastAPI is installed."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.caselog import CaseLog  # noqa: E402
from app.config import MAX_IMAGE_BYTES, NOTICE  # noqa: E402
from app.main import create_app  # noqa: E402

DB = Path(tempfile.mkdtemp()) / "caselog.db"
client = TestClient(create_app(db_path=DB))


def png(size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (180, 120, 90)).save(buf, "PNG")
    return buf.getvalue()


def assess(data: bytes = None, name="lesion.png", **form):
    form.setdefault("clinician", "dr-a")
    return client.post("/api/assess", files={"image": (name, png() if data is None else data, "image/png")},
                       data={k: v for k, v in form.items() if v is not None})


def test_health_reports_versions():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"].startswith("mock-")
    assert body["rules_version"].startswith("fuzzy-v")


def test_assess_returns_contract_shape():
    r = assess(age="64", site="back")
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"case_id", "c1", "c2", "notice"}
    assert body["notice"] == NOTICE
    assert set(body["c1"]["probs"]) == {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}
    assert body["c2"]["urgency"] in {"urgent", "routine", "monitor", "cannot_assess"}
    assert body["c2"]["inputs"]["age"] == 64


def test_assess_accepts_jpeg_without_age_or_site():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, "JPEG")
    r = assess(buf.getvalue(), name="lesion.jpg")
    assert r.status_code == 200, r.text
    assert r.json()["c2"]["inputs"]["site"] == "unknown"


@pytest.mark.parametrize("data, status, code", [
    (b"not an image", 400, "invalid_image"),
    (b"\0" * (MAX_IMAGE_BYTES + 1), 413, "image_too_large"),
])
def test_bad_files_use_the_error_shape(data, status, code):
    r = assess(data)
    assert r.status_code == status
    assert r.json() == {"error": code, "message": r.json()["message"]}


def test_renamed_non_image_is_still_rejected():
    r = assess(b"GIF89a fake", name="lesion.png")
    assert r.status_code == 400 and r.json()["error"] == "invalid_image"


@pytest.mark.parametrize("form, code", [
    ({"age": "121"}, "invalid_age"),
    ({"age": "old"}, "invalid_age"),
    ({"site": "elbow"}, "invalid_site"),
    ({"clinician": ""}, "invalid_clinician"),
])
def test_bad_fields_return_422(form, code):
    r = assess(**form)
    assert r.status_code == 422
    assert r.json()["error"] == code


def test_missing_image_is_a_malformed_request():
    r = client.post("/api/assess", data={"clinician": "dr-a"})
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_request"


# --- DERM-16: decisions and the case log -----------------------------------------------------

def new_case(**form) -> dict:
    r = assess(**form)
    assert r.status_code == 200, r.text
    return r.json()


def decide(case_id, final, reason=None, clinician="dr-a"):
    return client.post(f"/api/cases/{case_id}/decision",
                       json={"final_decision": final, "override_reason": reason, "clinician": clinician})


def test_every_assessment_is_logged_without_the_image():
    case = new_case(age="50", site="trunk")
    r = client.get(f"/api/cases/{case['case_id']}")
    assert r.status_code == 200
    row = r.json()
    assert row["recommended_urgency"] == case["c2"]["urgency"]
    assert row["final_decision"] is None and row["clinician"] == "dr-a"
    assert len(row["image_sha256"]) == 64
    assert "image" not in row and all(not str(v).startswith("iVBOR") for v in row.values())


def test_confirming_needs_no_reason():
    case = new_case()
    rec = case["c2"]["urgency"]
    if rec == "cannot_assess":
        pytest.skip("this test image picked the cannot-assess case")
    r = decide(case["case_id"], rec)
    assert r.status_code == 200, r.text
    assert r.json()["final_decision"] == rec and r.json()["decided_at"]


def test_override_needs_a_reason_and_is_logged():
    case = new_case()
    other = "monitor" if case["c2"]["urgency"] != "monitor" else "urgent"
    r = decide(case["case_id"], other)
    assert r.status_code == 422 and r.json()["error"] == "override_reason_required"
    r = decide(case["case_id"], other, reason="Lesion changed over 3 months")
    assert r.status_code == 200
    assert r.json()["override_reason"] == "Lesion changed over 3 months"


def test_a_case_is_decided_once():
    case = new_case()
    other = "monitor" if case["c2"]["urgency"] != "monitor" else "urgent"
    assert decide(case["case_id"], other, reason="first").status_code == 200
    r = decide(case["case_id"], other, reason="second")
    assert r.status_code == 409 and r.json()["error"] == "decision_already_recorded"


def test_unknown_case_and_bad_decision():
    assert client.get("/api/cases/nope").json()["error"] == "case_not_found"
    assert decide("nope", "urgent", "x").status_code == 404
    case = new_case()
    r = decide(case["case_id"], "biopsy", reason="x")
    assert r.status_code == 422 and r.json()["error"] == "invalid_decision"
    r = client.post(f"/api/cases/{case['case_id']}/decision", json={"final_decision": "urgent"})
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"


def test_review_screen_is_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "DermaScan" in r.text and "not a diagnosis" in r.text
    assert client.get("/app.js").status_code == 200


# --- DERM-54: hardening ------------------------------------------------------------------

class _BrokenService:
    """Stands in for a perception or reasoning failure we did not plan for."""
    model_version = "mock-cnn-v0"
    rules_version = "fuzzy-v0"

    def assess(self, *args, **kwargs):
        raise ValueError("bad C1 from the model")


def test_unexpected_errors_use_the_error_shape():
    broken = TestClient(create_app(service=_BrokenService()), raise_server_exceptions=False)
    r = broken.post("/api/assess", files={"image": ("x.png", png(), "image/png")}, data={"clinician": "dr-a"})
    assert r.status_code == 500
    body = r.json()
    assert body["error"] == "internal_error"
    assert "bad C1" not in body["message"]  # no internal detail reaches the screen


def test_phone_mpo_upload_is_assessed():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (90, 60, 40)).save(buf, "MPO", save_all=True,
                                                    append_images=[Image.new("RGB", (32, 32))])
    r = assess(buf.getvalue(), name="IMG_0001.jpg")
    assert r.status_code == 200, r.text


# --- N13: upload limits --------------------------------------------------------------------------------

def _too_large(r):
    return r.status_code == 413 and r.json()["error"] == "image_too_large" and "10 MB" in r.json()["message"]


def test_oversized_request_is_refused_from_its_length_without_reaching_the_app(monkeypatch):
    from app import service as service_module
    monkeypatch.setattr(service_module.AssessmentService, "assess", lambda *a, **k: pytest.fail("the app was reached"))
    assert _too_large(assess(b"\0" * (60 * 1024 * 1024)))


def test_a_declared_length_over_the_limit_is_refused_before_a_single_byte_is_read():
    import anyio

    from app.config import MAX_BODY_BYTES
    from app.limits import UploadLimit
    sent = []

    async def never(*_):
        pytest.fail("the body or the app was reached")

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "headers": [(b"content-length", str(MAX_BODY_BYTES + 1).encode())]}
    anyio.run(UploadLimit(never), scope, never, send)
    assert sent[0]["status"] == 413


def test_oversized_request_without_a_length_is_stopped_at_the_limit():
    """The TestClient sends the body as one message, so this drives the ASGI app directly, message by message."""
    import anyio

    from app.config import MAX_BODY_BYTES
    chunk, asked, sent = b"\0" * (1024 * 1024), 0, []
    head = (b"--b\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\n"
            b"Content-Type: image/png\r\n\r\n")

    async def receive():
        nonlocal asked
        asked += 1
        return {"type": "http.request", "body": head if asked == 1 else chunk, "more_body": True}  # never ends

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/api/assess", "raw_path": b"/api/assess", "query_string": b"", "root_path": "",
             "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
    anyio.run(create_app(db_path=DB), scope, receive, send)
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert [m["status"] for m in starts] == [413]
    assert asked <= MAX_BODY_BYTES // len(chunk) + 3


def test_a_large_accepted_upload_is_never_written_to_disk(monkeypatch):
    """The model card says images are not written to disk. Starlette would move a file over 1 MB to a temporary file."""
    import random
    import tempfile as tf
    rolled = []
    original = tf.SpooledTemporaryFile.rollover
    monkeypatch.setattr(tf.SpooledTemporaryFile, "rollover", lambda self: (rolled.append(1), original(self))[1])
    noise = Image.frombytes("RGB", (1750, 1750), random.Random(1).randbytes(1750 * 1750 * 3))
    buf = io.BytesIO()
    noise.save(buf, "PNG", compress_level=0)
    data = buf.getvalue()
    assert 8 * 1024 * 1024 < len(data) < MAX_IMAGE_BYTES
    r = assess(data)
    assert r.status_code == 200, r.text
    assert rolled == []


def _image_bytes(fmt, size=(32, 32), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size).save(buf, fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF", "EPS", "WEBP", "PPM"])
def test_other_formats_are_refused_without_a_decoder(fmt, monkeypatch):
    from PIL import ImageFile
    data = _image_bytes(fmt)
    monkeypatch.setattr(ImageFile.ImageFile, "load", lambda self: pytest.fail(f"{fmt} was decoded"))
    r = assess(data)
    assert r.status_code == 400 and r.json() == {"error": "invalid_image", "message": "File is not a JPEG or PNG"}


def test_too_many_pixels_are_refused_before_decoding(monkeypatch):
    from PIL import ImageFile
    data = _image_bytes("PNG", (10_001, 5_000), "1")  # a few kB on the wire, 50 million pixels decoded
    monkeypatch.setattr(ImageFile.ImageFile, "load", lambda self: pytest.fail("the image was decoded"))
    r = assess(data)
    assert r.status_code == 413 and r.json()["error"] == "image_too_large" and "million pixels" in r.json()["message"]


# --- N20: long reasons and a locked log ---------------------------------------------------------------

def test_a_reason_has_the_same_limit_as_the_screen():
    from app.config import MAX_REASON_CHARS
    assert f'maxlength="{MAX_REASON_CHARS}"' in client.get("/").text
    case = new_case()
    r = decide(case["case_id"], "routine", reason="x" * (MAX_REASON_CHARS + 1))
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"
    assert client.get(f"/api/cases/{case['case_id']}").json()["final_decision"] is None
    assert decide(case["case_id"], "routine", reason="x" * MAX_REASON_CHARS).status_code == 200


def test_a_locked_case_log_says_so_and_saves_nothing(tmp_path, monkeypatch):
    import sqlite3
    db = tmp_path / "log.db"
    api = TestClient(create_app(db_path=db))
    files = {"image": ("x.png", png(), "image/png")}
    assert api.post("/api/assess", files=files, data={"clinician": "dr-a"}).status_code == 200
    connect = sqlite3.connect
    monkeypatch.setattr("app.caselog.sqlite3.connect", lambda p: connect(p, timeout=0.1))
    other = connect(db)
    other.execute("BEGIN EXCLUSIVE")
    try:
        r = api.post("/api/assess", files=files, data={"clinician": "dr-a"})
    finally:
        other.rollback()
        other.close()
    assert r.status_code == 503 and r.json()["error"] == "case_log_busy" and "nothing was saved" in r.json()["message"]
    assert CaseLog(db).count() == 1


def test_screen_uses_clinical_wording():
    js = client.get("/app.js").text
    assert "Suspected cancer pathway referral (NICE NG12)" in js
    assert "seen within 2 weeks" not in js
    assert "Actinic keratosis / intraepidermal carcinoma" in js
    assert "revokeObjectURL" in js
    assert 'id="rule-details"' in client.get("/").text
