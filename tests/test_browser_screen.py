"""The review screen in a real browser (audit N3, N4, N8, N11, N19).

A stand-in model with known answers sits behind the real API, rules, case log and screen, so each test knows what
must appear. Needs Playwright and Chromium: `pip install playwright uvicorn && playwright install chromium`, or set
DERMASCAN_CHROME to an installed Chrome. In CI (DERMASCAN_CI_BROWSER=1) a missing browser fails instead of skipping.
"""
from __future__ import annotations

import base64
import io
import os
import socket
import sqlite3
import threading
import time

import pytest
from PIL import Image

if os.environ.get("DERMASCAN_CI_BROWSER") != "1":
    pytest.importorskip("playwright", reason="Playwright not installed")
    pytest.importorskip("uvicorn", reason="uvicorn not installed")
import uvicorn  # noqa: E402
from playwright.sync_api import expect, sync_playwright  # noqa: E402

from app.caselog import CaseLog  # noqa: E402
from app.main import create_app  # noqa: E402
from app.service import AssessmentService  # noqa: E402

RED, GREEN, BLUE, GREY = (170, 60, 50), (50, 150, 70), (40, 60, 190), (128, 128, 128)


def _probs(mel=0.01, bcc=0.01, akiec=0.01):
    return {"akiec": akiec, "bcc": bcc, "bkl": 0.02, "df": 0.01, "mel": mel,
            "nv": round(1 - mel - bcc - akiec - 0.04, 4), "vasc": 0.01}


class KnownModel:
    """P(melanoma) depends on the colour of the image, so every test image has a known answer."""
    model_version = "cnn-stand-in-v1"

    def __init__(self):
        self.delay = 0.0
        self.calls = 0

    def c1(self, image: bytes, image_sha256: str) -> dict:
        self.calls += 1
        time.sleep(self.delay)
        r, g, b = Image.open(io.BytesIO(image)).convert("RGB").resize((1, 1)).getpixel((0, 0))
        ok = True
        if r > 150:                       # RED: clear melanoma -> urgent at any age
            probs = _probs(mel=0.9)
        elif g > 140:                     # GREEN: clear nevus -> monitor
            probs = _probs()
        elif b > 150:                     # BLUE: some melanoma evidence -> urgent only for an older patient
            probs = _probs(mel=0.27)
        else:                             # GREY: refused by the gate
            probs, ok = _probs(), False
        heat = io.BytesIO()
        Image.new("RGB", (32, 32), (r, g, b)).save(heat, "PNG")
        return {"image_id": f"sha256:{image_sha256}", "probs": probs,
                "p_malignant": round(probs["mel"] + probs["bcc"] + probs["akiec"], 4), "entropy": 0.2,
                "in_distribution": ok, "ood_score": 1.0, "ood_reason": None if ok else "out_of_scope",
                "heatmap_png_b64": base64.b64encode(heat.getvalue()).decode(), "heatmap_class": "mel" if probs["mel"] > 0.5 else "nv",
                "model_version": self.model_version}


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("DERMASCAN_CHROME") or None, args=["--no-sandbox"])
        yield b
        b.close()


@pytest.fixture
def screen(browser, tmp_path):
    """(page, model, case-log path) with a reviewer signed in."""
    model, db = KnownModel(), tmp_path / "caselog.db"
    api = create_app(AssessmentService(caselog=CaseLog(db), perception=model))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    page = browser.new_page()
    page.set_default_timeout(8000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{port}/")
    page.fill("#reviewer-input", "dr-test")
    page.press("#reviewer-input", "Enter")
    yield page, model, db
    page.close()
    server.should_exit = True
    thread.join(timeout=5)
    assert errors == []


def image(tmp_path, name, colour):
    path = tmp_path / name
    Image.new("RGB", (600, 450), colour).save(path)
    return path


def assess(page, path, age="", site=""):
    page.set_input_files("#image", str(path))
    page.fill("#age", age)
    page.select_option("#site", site)
    page.click("#assess-button")


def rows(db):
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM cases ORDER BY rowid")]


def colour_of(page, selector):
    page.wait_for_function("s => { const i = document.querySelector(s); return i.complete && i.naturalWidth > 0; }",
                           arg=selector)
    return tuple(page.evaluate("""s => { const i = document.querySelector(s), c = document.createElement('canvas');
        c.width = c.height = 1; const x = c.getContext('2d'); x.drawImage(i, 0, 0, 1, 1);
        return Array.from(x.getImageData(0, 0, 1, 1).data).slice(0, 3); }""", selector))


# --- the result is the server's result ---------------------------------------------------

@pytest.mark.parametrize("colour, badge, meaning", [
    (RED, "urgent", "Suspected cancer pathway referral (NICE NG12)"),
    (GREEN, "monitor", "GP follow-up"),
    (GREY, "cannot assess", "Cannot assess this image. Refer for specialist review."),
])
def test_badge_and_meaning_match_the_logged_recommendation(screen, tmp_path, colour, badge, meaning):
    page, _, db = screen
    assess(page, image(tmp_path, "case.png", colour), age="50", site="back")
    expect(page.locator("#step-result")).to_be_visible()
    assert page.locator("#urgency-badge").text_content() == badge
    assert page.inner_text("#urgency-meaning") == meaning
    assert rows(db)[0]["recommended_urgency"] == badge.replace(" ", "_")
    expect(page.locator("#mock-note")).to_be_hidden()


def test_age_and_site_reach_the_rules_and_the_log(screen, tmp_path):
    page, _, db = screen
    blue = image(tmp_path, "blue.png", BLUE)
    assess(page, blue, age="75", site="face")
    expect(page.locator("#urgency-badge")).to_have_text("urgent")  # floor F3: older patient
    assert (rows(db)[0]["age"], rows(db)[0]["site"]) == (75, "face")
    assert page.inner_text("#case-line") == "For blue.png · age 75 · body site face"


@pytest.mark.parametrize("final, colour", [("urgent", RED), ("monitor", GREEN)])
def test_confirming_saves_that_decision(screen, tmp_path, final, colour):
    page, _, db = screen
    assess(page, image(tmp_path, "c.png", colour), age="50", site="back")
    page.check(f"input[name=final][value={final}]")
    page.click("#decision-form button")
    expect(page.locator("#saved")).to_be_visible()
    expect(page.locator("#saved")).to_contain_text(f"Saved to the case log: {final} (confirmed) by dr-test")
    row = rows(db)[0]
    assert (row["final_decision"], row["clinician"], row["override_reason"]) == (final, "dr-test", None)


def test_override_needs_a_reason_and_saves_the_chosen_level(screen, tmp_path):
    page, _, db = screen
    assess(page, image(tmp_path, "c.png", RED), age="50", site="back")
    page.check("input[name=final][value=routine]")
    page.click("#decision-form button")
    expect(page.locator("#decision-error")).to_have_text("A reason is required.")
    assert rows(db)[0]["final_decision"] is None
    page.fill("#reason", "Known lesion, stable for years")
    page.click("#decision-form button")
    expect(page.locator("#saved")).to_contain_text("routine (override of urgent)")
    assert (rows(db)[0]["final_decision"], rows(db)[0]["override_reason"]) == ("routine", "Known lesion, stable for years")


def test_a_refused_image_shows_no_reading_and_needs_a_reason(screen, tmp_path):
    page, _, _ = screen
    assess(page, image(tmp_path, "c.png", GREY))
    expect(page.locator("#cannot-note")).to_be_visible()
    expect(page.locator("#cannot-note")).to_contain_text("does not look like a dermoscopic image")
    expect(page.locator("#heatmap-figure")).to_be_hidden()
    assert page.locator("#probs-table tr").count() == 0
    assert page.locator("input[name=final]:checked").count() == 0
    expect(page.locator("#reason-label")).to_have_text("Reason (required)")


def test_a_model_failure_is_a_case_the_clinician_decides(screen, tmp_path):
    page, model, db = screen
    model.c1 = lambda *_: 1 / 0
    assess(page, image(tmp_path, "c.png", RED), age="50", site="back")
    expect(page.locator("#cannot-note")).to_be_visible()
    expect(page.locator("#cannot-note")).to_contain_text("The model failed on this image")
    assert page.locator("#probs-table tr").count() == 0
    page.check("input[name=final][value=urgent]")
    page.fill("#reason", "Suspicious to the eye")
    page.click("#decision-form button")
    expect(page.locator("#saved")).to_be_visible()
    assert (rows(db)[0]["ood_reason"], rows(db)[0]["final_decision"]) == ("model_error", "urgent")


# --- N3: blank context --------------------------------------------------------------------

def test_blank_age_and_site_are_named_beside_the_result(screen, tmp_path):
    page, _, _ = screen
    blue = image(tmp_path, "blue.png", BLUE)
    assess(page, blue)
    expect(page.locator("#urgency-badge")).to_have_text("routine")  # the same image is urgent at 75 (test above)
    expect(page.locator("#context-note")).to_be_visible()
    expect(page.locator("#context-note")).to_contain_text("Age and body site not given")
    expect(page.locator("#context-note")).to_contain_text("may be less urgent than it should be")


@pytest.mark.parametrize("colour, age, site", [(GREEN, "50", "back"), (RED, "", ""), (GREY, "", "")])
def test_no_context_note_when_nothing_could_change(screen, tmp_path, colour, age, site):
    page, _, _ = screen
    assess(page, image(tmp_path, "c.png", colour), age=age, site=site)
    expect(page.locator("#step-result")).to_be_visible()
    expect(page.locator("#context-note")).to_be_hidden()


# --- N11: the result stays with its own image ---------------------------------------------

def test_the_form_is_locked_while_an_image_is_assessed(screen, tmp_path):
    page, model, _ = screen
    model.delay = 1.0
    assess(page, image(tmp_path, "a.png", RED), age="50", site="back")
    expect(page.locator("#assess-button")).to_have_text("Assessing...")
    for field in ("#image", "#age", "#site", "#assess-button", "#change-reviewer"):
        expect(page.locator(field)).to_be_disabled()
    expect(page.locator("#step-result")).to_be_visible()
    expect(page.locator("#image")).to_be_enabled()
    assert model.calls == 1


def test_a_new_choice_never_changes_the_picture_of_the_result(screen, tmp_path):
    page, _, _ = screen
    assess(page, image(tmp_path, "a_red.png", RED), age="50", site="back")
    expect(page.locator("#step-result")).to_be_visible()
    page.set_input_files("#image", str(image(tmp_path, "b_green.png", GREEN)))
    assert colour_of(page, "#result-image") == RED and page.inner_text("#urgency-badge").lower() == "urgent"
    assert colour_of(page, "#preview") == GREEN
    expect(page.locator("#stale-note")).to_contain_text("This result is still for a_red.png")


def test_even_a_forced_switch_during_the_request_keeps_the_pair(screen, tmp_path):
    """The audit's case: another file arrives while the first is being assessed (here the lock is bypassed)."""
    page, model, _ = screen
    model.delay = 0.8
    assess(page, image(tmp_path, "a_red.png", RED), age="50", site="back")
    page.evaluate("document.getElementById('assess-fields').disabled = false")
    page.set_input_files("#image", str(image(tmp_path, "b_green.png", GREEN)))
    expect(page.locator("#urgency-badge")).to_have_text("urgent")
    assert colour_of(page, "#result-image") == RED == colour_of(page, "#heatmap")
    assert page.inner_text("#case-line").startswith("For a_red.png")


@pytest.mark.parametrize("change", [lambda p: p.fill("#age", "20"), lambda p: p.select_option("#site", "ear")])
def test_changed_age_or_site_is_flagged(screen, tmp_path, change):
    page, _, _ = screen
    assess(page, image(tmp_path, "a.png", GREEN), age="50", site="back")
    expect(page.locator("#stale-note")).to_be_hidden()
    change(page)
    expect(page.locator("#stale-note")).to_be_visible()
    expect(page.locator("#stale-note")).to_contain_text("does not use the new details")
    page.fill("#age", "50")
    page.select_option("#site", "back")
    expect(page.locator("#stale-note")).to_be_hidden()


def test_a_failed_assessment_keeps_the_earlier_case(screen, tmp_path):
    page, _, db = screen
    assess(page, image(tmp_path, "a.png", RED), age="50", site="back")
    page.check("input[name=final][value=urgent]")
    page.click("#decision-form button")
    expect(page.locator("#saved")).to_be_visible()
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assess(page, bad)
    expect(page.locator("#assess-error")).to_contain_text("Cannot assess this file")
    assert colour_of(page, "#result-image") == RED and len(rows(db)) == 1


# --- N19: cases without a decision ---------------------------------------------------------

def test_the_screen_asks_before_leaving_a_case_undecided(screen, tmp_path):
    page, model, db = screen
    assess(page, image(tmp_path, "a.png", RED), age="50", site="back")
    expect(page.locator("#step-result")).to_be_visible()
    assess(page, image(tmp_path, "b.png", GREEN), age="40", site="back")
    expect(page.locator("#open-case")).to_be_visible()
    assert model.calls == 1
    page.click("#go-decide")
    page.check("input[name=final][value=urgent]")
    page.click("#decision-form button")
    expect(page.locator("#saved")).to_be_visible()
    page.click("#assess-button")
    expect(page.locator("#urgency-badge")).to_have_text("monitor")
    assert [r["final_decision"] for r in rows(db)] == ["urgent", None]
    page.click("#change-reviewer")
    expect(page.locator("#open-case")).to_be_visible()
    page.click("#leave-open")
    expect(page.locator("#step-reviewer")).to_be_visible()


# --- N20: keyboard and screen readers -------------------------------------------------------

def test_result_is_announced_and_focused_and_the_page_has_a_main_landmark(screen, tmp_path):
    page, _, _ = screen
    assert page.locator("main").count() == 1
    assess(page, image(tmp_path, "a.png", RED), age="50", site="back")
    expect(page.locator("#announce")).to_contain_text("Result: urgent")
    assert page.locator("#announce").get_attribute("role") == "status"
    assert page.evaluate("document.activeElement.id") == "result-title"


def test_no_sideways_scrolling_on_a_phone(screen, tmp_path):
    page, _, _ = screen
    page.set_viewport_size({"width": 375, "height": 800})
    assess(page, image(tmp_path, "a.png", BLUE))
    expect(page.locator("#step-result")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
