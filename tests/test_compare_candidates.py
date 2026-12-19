"""DERM-26 follow-up: rule 5 on the laptop budget and the pairwise comparison (numpy only)."""
import json

import numpy as np
import pytest

from perception.compare_candidates import apply_rule5, compare, main
from tests.test_select_model import fake_run


def _c(ba, members=1):
    return {"balanced_accuracy": ba, "members": ["m"] * members}


def test_rule5_prefers_faster_within_near_tie():
    cands = {"big|none": _c(0.797), "small|none": _c(0.794), "slow|dihedral8": _c(0.823)}
    out = apply_rule5(cands, {"big|none": 1.06, "small|none": 0.21, "slow|dihedral8": 19.9})
    assert out["eligible"] == ["big|none", "small|none"]  # the slow one is over 3 s
    assert out["pick"] == "small|none"                      # 0.003 below the best, and faster


def test_rule5_keeps_the_best_when_the_gap_is_beyond_the_tie():
    cands = {"big|none": _c(0.82), "small|none": _c(0.79)}
    assert apply_rule5(cands, {"big|none": 1.0, "small|none": 0.2})["pick"] == "big|none"


def test_rule5_with_nothing_under_budget():
    assert apply_rule5({"a|none": _c(0.8)}, {"a|none": 5.0})["pick"] is None


def _runs():
    labels = np.random.default_rng(1).integers(0, 7, 600)
    return {"resnet18-baseline": fake_run(labels, 1.5, 1), "other": fake_run(labels, 1.6, 2)}


def test_compare_reports_pairs_and_rule5():
    out = compare(_runs(), ["other|none", "resnet18-baseline|none"],
                  {"other|none": 1.0, "resnet18-baseline|none": 0.2}, n_boot=100)
    pair = out["paired_bootstrap"]["other|none minus resnet18-baseline|none"]
    assert pair["ci_low"] <= pair["diff"] <= pair["ci_high"] and pair["groups"] == 300
    assert out["rule5_on_laptop_budget"]["eligible"] == ["other|none", "resnet18-baseline|none"]
    assert set(out["candidates"]["other|none"]["per_class_recall"]) == {
        "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}


def test_compare_rejects_unknown_candidates():
    with pytest.raises(ValueError, match="unknown"):
        compare(_runs(), ["nope|none"], {}, n_boot=10)


def test_cli_writes_json(tmp_path):
    paths = []
    for name, run in _runs().items():
        p = tmp_path / f"{name}.npz"
        np.savez(p, **run)
        paths.append(str(p))
    out = tmp_path / "served.json"
    assert main(["--inputs", *paths, "--candidate", "other|none", "--candidate", "resnet18-baseline|none",
                 "--laptop-seconds", "other|none=1.0", "--laptop-seconds", "resnet18-baseline|none=0.2",
                 "--n-boot", "50", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["rule5_on_laptop_budget"]["pick"] in ("other|none", "resnet18-baseline|none")
