"""DERM-27 audit helpers: selection on training rates, infeasibility reasons, the fallback, shifting one input."""
import json

import numpy as np

from reasoning.derm27_audit import choose, fallback_choice, shift_input
from reasoning.fuzzy import RULES_V1

SHIFTS = [0.05, 0.0, -0.05, -0.1]


def rates(mel_k, mal_k, n_mel=100, n_mal=200):
    return {"mel_urgent": (np.array(mel_k), n_mel), "mal_referred": (np.array(mal_k), n_mal)}


def test_smallest_move_wins_even_when_a_loosening_shift_also_qualifies():
    r = rates([86, 86, 90, 92], [196, 196, 196, 196])
    i, reason = choose(r, SHIFTS, "mel_urgent", 0.85, ("mal_referred", 0.95))
    assert SHIFTS[i] == 0.0 and reason == "feasible"   # not +0.05, which the first crossfit version picked


def test_infeasible_reasons_are_named():
    i, reason = choose(rates([80, 81, 82, 84], [196] * 4), SHIFTS, "mel_urgent", 0.85, ("mal_referred", 0.95))
    assert i is None and "unreachable" in reason
    i, reason = choose(rates([90] * 4, [180] * 4), SHIFTS, "mel_urgent", 0.85, ("mal_referred", 0.95))
    assert i is None and "below 0.95" in reason


def test_fallback_takes_the_highest_rate_only_when_the_target_is_unreachable():
    i, why = fallback_choice(rates([80, 81, 84, 84], [0] * 4), SHIFTS, "mel_urgent", 0.85)
    assert SHIFTS[i] == -0.05 and why.startswith("fallback")   # ties: the smaller move
    i, why = fallback_choice(rates([80, 86, 90, 92], [0] * 4), SHIFTS, "mel_urgent", 0.85)
    assert SHIFTS[i] == 0.0 and why.startswith("decoupled")


def test_shift_input_moves_only_the_named_input():
    base = json.loads(RULES_V1.read_text())
    spec = shift_input(base, "malignancy", -0.05)
    assert spec["inputs"]["malignancy"]["terms"]["high"]["params"] == [0.5, 0.75, 1, 1]
    assert spec["inputs"]["melanoma"] == base["inputs"]["melanoma"]
    assert spec["rules"] == base["rules"]


def test_cluster_bootstrap_keeps_lesions_together():
    from reasoning.derm27_audit import cluster_bootstrap_rate
    hit = np.array([1, 1, 0, 0, 1, 1])
    groups = np.array(["a", "a", "b", "b", "c", "c"])  # each lesion all-or-nothing
    r = cluster_bootstrap_rate(hit, groups, n_boot=500)
    assert r["rate"] == round(4 / 6, 4) and r["n_lesions"] == 3
    # with whole lesions resampled, every bootstrap rate is a multiple of 1/3
    assert r["lesion_bootstrap_ci95"][0] in (0.0, round(1 / 3, 4), round(2 / 3, 4), 1.0)
    assert r["design_effect"] > 1  # perfectly clustered data


def test_lesion_definitions_order():
    # any >= weighted share >= all, for every shift, on a tiny synthetic set
    import pandas as pd
    from reasoning.derm27_audit import melanoma_lesion_definitions

    class A:  # minimal stand-in for Arrays
        shifts = [0.0, -0.05, -0.075]
        is_mel = np.array([True, True, True, True, False])
        urgent = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [1, 1, 1], [0, 0, 0]], bool)

    df = pd.DataFrame({"lesion_id": ["a", "a", "b", "c", "d"]})
    out = melanoma_lesion_definitions(df, A)
    for v in out.values():
        assert v["lesion_any_image"]["rate"] >= v["lesion_weighted_share"] >= v["lesion_all_images"]["rate"]
    assert out["+0.000"]["lesion_all_images"]["k"] == 1  # only lesion c has every image urgent
    assert out["-0.075"]["lesion_all_images"]["k"] == 3


def test_selection_optimism_zero_when_halves_identical():
    # if every half's held-out data equals its training data, choosing and scoring agree: optimism is exactly 0
    from reasoning import derm27_audit as m

    class A:
        shifts = [0.0, -0.05]
        def rates(self, idx):
            return {"mel_urgent": (np.array([80, 90]), 100), "mal_referred": (np.array([96, 96]), 100)}

    splits = [(0, 0, np.arange(3), np.arange(3)), (0, 1, np.arange(3), np.arange(3))]
    out = m.selection_optimism(A(), splits)
    assert all(v["optimism"] == 0 for v in out.values())
    assert out["B|decoupled+fallback"]["train_rate_at_chosen_shift"] == 0.9  # 89% target needs the -0.05 shift
