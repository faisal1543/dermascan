"""DERM-29: the model card is reachable from the application (O5: "model card in the interface")."""
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app
from app.model_card import CARD_PATH, DESCRIBES, card_page, render_markdown
from app.service import AssessmentService

ROOT = Path(__file__).resolve().parents[1]


class Fixed:
    def __init__(self, version):
        self.model_version = version

    def c1(self, image, image_sha256):  # never called here
        raise AssertionError


def client(version="mock-cnn-v0", tmp_path=None):
    service = AssessmentService(perception=Fixed(version))
    return TestClient(create_app(service=service, db_path=tmp_path / "log.db" if tmp_path else ":memory:"))


def described_version():
    return DESCRIBES.search(CARD_PATH.read_text()).group(1)


def test_card_names_the_model_and_its_limits():
    md = CARD_PATH.read_text()
    assert described_version() == "cnn-resnet18-baseline-none-v1"
    for needed in ("Intended use", "Out of scope", "Calibration", "Melanoma one-vs-rest ECE", "Subgroup performance",
                   "Known failure modes", "Validation limitations", "Provenance", "not computable", "T = 1.4213"):
        assert needed in md, needed


def test_card_states_unapproved_items_and_perception_limit_without_claiming_a_pass():
    md = CARD_PATH.read_text()
    for needed in ("perception limitation", "cannot reliably compensate", "Awaiting formal approval",
                   "fuzzy-v0.2", "not met", "image level", "lesion level", "0.418356", "about 87%"):
        assert needed in md, needed
    assert "O2 is met" not in md and "meets O2" not in md


def test_model_card_page_is_served_and_matches_the_markdown(tmp_path):
    r = client(described_version(), tmp_path).get("/model-card")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "the model this card describes" in r.text
    assert "<table>" in r.text and "Melanoma one-vs-rest ECE" in r.text
    assert "not a diagnosis" in r.text


def test_page_warns_when_the_running_model_is_not_the_card_model(tmp_path):
    r = client("mock-cnn-v0", tmp_path).get("/model-card")
    assert 'role="alert"' in r.text and "do not apply to the running model" in r.text


def test_review_screen_links_to_the_card():
    page = (ROOT / "app" / "static" / "index.html").read_text()
    assert page.count('href="/model-card"') == 2  # header and the "Model output" section


def test_renderer_escapes_html():
    out = render_markdown("<script>alert(1)</script> and **bold** `x<y`")
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "<strong>bold</strong>" in out and "<code>x&lt;y</code>" in out


def test_renderer_tables_lists_and_headings():
    out = render_markdown("## Title\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n- one\n- two\n  continued\n\nText.")
    assert '<h2 id="title">Title</h2>' in out
    assert "<th scope=\"col\">A</th>" in out and "<td>2</td>" in out and "|---|" not in out
    assert "<li>two continued</li>" in out and "<p>Text.</p>" in out


def test_missing_card_names_nothing(tmp_path):
    card = tmp_path / "card.md"
    card.write_text("# Card\n\nNo version line.")
    assert "an unnamed model" in card_page("x", card)
