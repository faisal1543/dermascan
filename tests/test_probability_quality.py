"""N2: the published comparison of probability quality is what the code gives."""
import json

from evaluation import probability_quality
from evaluation.guard import ROOT

OUT = ROOT / "results" / "derm29_probability_quality"


def test_published_figures_are_reproducible():
    r = probability_quality.run()
    saved = json.loads((OUT / "probability_quality.json").read_text())
    for name, m in r["models"].items():
        for k, v in m.items():
            assert abs(v - saved["models"][name][k]) < 1e-9, (name, k)
    for k, d in r["served_minus_other"].items():
        assert abs(d["difference"] - saved["served_minus_other"][k]["difference"]) < 1e-9
        assert d["ci95"][0] > 0  # the served model is worse on both, and the interval excludes zero
    assert probability_quality.report(saved) == (OUT / "README.md").read_text()
