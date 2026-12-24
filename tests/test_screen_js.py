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



# --- N8: the reasons agree with the result; N3: blank context -----------------------------------------------

def run_js(expression: str, *args):
    """Evaluate an expression with the pure helper functions of app.js loaded."""
    names = ("ruleLevel", "evidenceOnly", "splitReasons", "contextNote")
    script = ("const src=require('fs').readFileSync(process.argv[1],'utf8');" +
              "".join(f"eval(src.match(/function {n}[\\s\\S]*?\\n}}\\n/)[0]);" for n in names) +
              "const args=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              f"console.log(JSON.stringify({expression}));")
    out = subprocess.run(["node", "-e", script, str(APP_JS)], input=json.dumps(args), capture_output=True, text=True,
                         check=True).stdout
    return json.loads(out)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


@needs_node
def test_the_screen_reads_the_level_of_every_rule():
    from reasoning.fuzzy import TriageEngine
    rules = [r for r in TriageEngine().rules if r["kind"] != "gate"]
    levels = run_js("args[0].map(ruleLevel)", rules)
    assert levels == [r.get("then") or r["at_least"] for r in rules]


@needs_node
def test_a_monitor_result_never_also_advises_a_referral():
    """The audit's case: P(melanoma) 0.225, P(malignant) 0.256 gives monitor, and R2 fires at the same time."""
    from reasoning.fuzzy import CLASSES, TriageEngine
    p = {c: 0.0 for c in CLASSES} | {"mel": 0.225, "bcc": 0.031, "nv": 0.744}
    c2 = TriageEngine().assess({f"p_{c}": v for c, v in p.items()} | {"in_distribution": True}, age=40, site="back")
    assert c2["urgency"] == "monitor" and {"R2", "R5"} <= {r["id"] for r in c2["fired_rules"]}
    shown = run_js("splitReasons(args[0], args[1])", "monitor", c2["fired_rules"])
    assert shown["reasons"] and shown["others"]
    assert all("refer" not in t.lower() and "review" not in t.lower() for t in shown["reasons"] + shown["others"])


@needs_node
def test_every_validation_result_has_reasons_that_agree_with_it():
    import csv
    from evaluation.guard import ROOT, split_rows
    from reasoning.fuzzy import TriageEngine
    val = {r["image_id"] for r in split_rows("val")}
    engine, cases = TriageEngine(), []
    with open(ROOT / "results/derm53_calibration/val_predictions_resnet18-baseline-none.csv", newline="") as f:
        for row in csv.DictReader(f):
            assert row["image_id"] in val
            age = float(row["age"]) if row["age"] else None
            c1 = {k: float(v) for k, v in row.items() if k.startswith("p_") or k == "entropy"}
            cases.append(engine.assess(c1, age=age, site=row["localization"]))
    shown = run_js("args[0].map(c => splitReasons(c.urgency, c.fired_rules))",
                   [{"urgency": c["urgency"], "fired_rules": c["fired_rules"]} for c in cases])
    assert len(shown) == 1503 and all(s["reasons"] for s in shown)
    for c, s in zip(cases, shown):
        texts = " ".join(s["others"]).lower() + (" ".join(s["reasons"]).lower() if c["urgency"] == "monitor" else "")
        assert "referral" not in texts and "review" not in texts, (c["urgency"], s)


@needs_node
@pytest.mark.parametrize("inputs, urgency, expected", [
    ({"age": None, "site": "back"}, "monitor", "Age not given"),
    ({"age": 60, "site": "unknown"}, "routine", "Body site not given"),
    ({"age": None, "site": "unknown"}, "monitor", "Age and body site not given"),
    ({"age": 0, "site": "back"}, "monitor", ""),          # age 0 is an age, not a blank
    ({"age": None, "site": "unknown"}, "urgent", ""),     # cannot go higher
    ({"age": None, "site": "unknown"}, "cannot_assess", ""),
])
def test_blank_context_note(inputs, urgency, expected):
    text = run_js("contextNote(args[0], args[1])", inputs, urgency)
    assert text.startswith(expected) and bool(text) == bool(expected)
