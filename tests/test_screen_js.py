"""R12: the screen says when the heatmap explains a benign class but the case is referred (needs Node.js)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_heatmap_caveat():
    script = (
        "const src=require('fs').readFileSync(process.argv[1],'utf8');"
        "eval(src.match(/function heatmapCaveat[\\s\\S]*?\\n}\\n/)[0]);"
        "console.log(JSON.stringify([['nv','urgent'],['bkl','routine'],['mel','urgent'],['nv','monitor'],"
        "['akiec','routine']].map(([c,u])=>heatmapCaveat(c,u).length>0)));")
    out = subprocess.run(["node", "-e", script, str(APP_JS)], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [True, True, False, False, False]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_app_js_parses():
    subprocess.run(["node", "--check", str(APP_JS)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_caveat_is_neutral_for_an_uncertainty_only_referral():
    """F1 ('uncertainty high -> at least routine') can refer a case with no cancer evidence: e.g. nv top at 0.55,
    P(malignant) 0.2, high entropy. The caveat must not claim cancer evidence (Maged's review of #32)."""
    script = (
        "const src=require('fs').readFileSync(process.argv[1],'utf8');"
        "eval(src.match(/function heatmapCaveat[\\s\\S]*?\\n}\\n/)[0]);"
        "console.log(JSON.stringify(heatmapCaveat('nv','routine')));")
    text = json.loads(subprocess.run(["node", "-e", script, str(APP_JS)], capture_output=True, text=True,
                                     check=True).stdout)
    assert text and "cancer" not in text.lower() and "listed under Why" in text


def test_f1_alone_refers_a_benign_looking_case():
    """The scenario above is real: F1 alone lifts a benign-top, low-malignancy, high-entropy case to routine."""
    from reasoning.fuzzy import CLASSES, TriageEngine
    p = {c: 0.0 for c in CLASSES} | {"nv": 0.55, "bkl": 0.25, "mel": 0.12, "bcc": 0.08}
    c2 = TriageEngine().assess({f"p_{c}": v for c, v in p.items()} | {"p_malignant": 0.2, "entropy": 0.95,
                                                                        "in_distribution": True})
    applied = {r["id"] for r in c2["fired_rules"] if r.get("applied", True)}
    assert c2["urgency"] in ("routine", "urgent") and "F1" in applied

