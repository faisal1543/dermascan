"""N8 and N16: the rule file's words were corrected on 24 Dec 2026. Nothing that decides a case may move with them."""
import csv
import hashlib
import json

from evaluation.guard import ROOT, split_rows
from reasoning.fuzzy import ACTIVE_RULES, TriageEngine

WORDS = ("explanation", "source")
# SHA-256 of the active rules without their words, taken from the file as merged in PR #31 (20 Dec 2026).
LOGIC_SHA256 = "73bf2c0fd3369e6e89ac545d4ea5c410dda2523dad684122bb70ea0df0dee493"
# SHA-256 of "image_id,urgency,score" for the 1,503 validation images, from the same file.
RESULTS_SHA256 = "ac69eb57f83e14082e8edfa3f65698cde17fec68414deaec4ba91486435cb9ea"


def logic(spec: dict) -> str:
    keep = {k: spec[k] for k in ("version", "inputs", "output")}
    keep["rules"] = [{k: v for k, v in r.items() if k not in WORDS} for r in spec["rules"]]
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


def results(engine: TriageEngine) -> str:
    val = {r["image_id"] for r in split_rows("val")}
    lines = []
    with open(ROOT / "results/derm53_calibration/val_predictions_resnet18-baseline-none.csv", newline="") as f:
        for row in csv.DictReader(f):
            assert row["image_id"] in val
            c1 = {k: float(v) for k, v in row.items() if k.startswith("p_") or k == "entropy"}
            c2 = engine.assess(c1, age=float(row["age"]) if row["age"] else None, site=row["localization"])
            lines.append(f"{row['image_id']},{c2['urgency']},{c2['score']}")
    assert len(lines) == 1503
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def test_the_rules_themselves_did_not_change():
    assert logic(json.loads(ACTIVE_RULES.read_text())) == LOGIC_SHA256


def test_every_validation_recommendation_and_score_is_unchanged():
    assert results(TriageEngine()) == RESULTS_SHA256


def test_a_rule_that_can_fire_without_deciding_gives_no_advice():
    for rule in TriageEngine().rules:
        if rule["kind"] == "score":
            text = rule["explanation"].lower()
            assert not any(w in text for w in ("refer", "review", "follow-up")), (rule["id"], text)


def test_r3_does_not_cite_the_squamous_cell_recommendation_as_its_source():
    source = TriageEngine().by_id["R3"]["source"]
    assert "1.7.5" in source and "out of scope" in source and "1.7.4 (SCC)" not in source
