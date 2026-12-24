"""N3: the published blank-context counts are what the code gives, and context only ever raises a result."""
import json

from evaluation.guard import ROOT
from reasoning import blank_context

OUT = ROOT / "results" / "derm31_blank_context"


def test_published_figures_are_reproducible():
    res = blank_context.run()
    assert res == json.loads((OUT / "blank_context.json").read_text())
    assert blank_context.report(res) == (OUT / "README.md").read_text()


def test_blank_context_can_lower_but_never_raise():
    s = blank_context.run()["settings"]
    assert all(v["higher_than_recorded"] == 0 for v in s.values())
    assert s["both_blank"]["lower_than_recorded"] == 88 and s["as_recorded"]["lower_than_recorded"] == 0
