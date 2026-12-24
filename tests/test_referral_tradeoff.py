"""N10: the published referral trade-off is what the code gives, and no document says rules cannot help."""
import json
import re

from evaluation.guard import ROOT
from reasoning import referral_tradeoff

OUT = ROOT / "results" / "derm30_referral_tradeoff"


def test_published_figures_are_reproducible():
    res, saved = referral_tradeoff.run(), json.loads((OUT / "referral_tradeoff.json").read_text())
    assert res["shifts"] == saved["shifts"]
    assert res["held_out_halves"].keys() == saved["held_out_halves"].keys()
    for k, v in res["held_out_halves"].items():
        assert abs(v - saved["held_out_halves"][k]) < 1e-9, k
    assert referral_tradeoff.report(saved) == (OUT / "README.md").read_text()
    assert saved["shifts"]["+0.0000"]["malignant_lesions_referred"] == [165, 176]  # the active rules, unchanged


def test_the_card_states_the_trade_off():
    card = re.sub(r"\s+", " ", (ROOT / "docs" / "model_card.md").read_text())
    assert "168 of 176 malignant lesions (95.5%)" in card and "31.5% to 37.9%" in card
    assert "Only a better perception model" not in card
