"""Claims that were wrong or out of date on 24 Dec 2026 must not come back (audit Part G)."""
import re

from evaluation.guard import ROOT

CARD = (ROOT / "docs" / "model_card.md").read_text()
CURRENT = [ROOT / "README.md", *(ROOT / "docs").glob("*.md"),
           ROOT / "results" / "derm28_ood" / "README.md"]


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_fr4_is_reported_as_not_met_with_its_figures():
    card = flat(CARD)
    assert "FR4 is not met" in card and "54.2%, target 95%" in card
    for path in CURRENT:
        for sentence in re.findall(r"[^.]*partly met[^.]*", flat(path.read_text())):
            assert re.search(r"before|was reported|still says", sentence), (path.name, sentence.strip()[:120])


def test_no_current_document_says_a_blank_field_never_lowers_urgency():
    for path in CURRENT:
        text = flat(path.read_text()).lower()
        assert "missing age or site never lowers" not in text and '"unknown" can never lower' not in text, path.name
    assert "88 of 1,503" in flat(CARD)


def test_the_card_states_the_known_limits():
    card = flat(CARD)
    for needed in ("Squamous cell carcinoma", "on the registered measure", "Brier", "phone and clinical photos of skin: not tested"):
        assert needed in card, needed
    assert "never stored" not in card and "not yet fitted" not in card
