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
