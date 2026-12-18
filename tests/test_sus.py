import pandas as pd
import pytest

from usability.sus import ITEMS, score_one, summarise


def row(values, participant="P01"):
    return {"participant": participant} | dict(zip(ITEMS, values))


def test_known_scores():
    assert score_one(row([5, 1] * 5)) == 100.0          # best possible
    assert score_one(row([1, 5] * 5)) == 0.0            # worst possible
    assert score_one(row([3] * 10)) == 50.0             # all neutral
    assert score_one(row([4, 2, 4, 2, 4, 2, 4, 2, 4, 2])) == 75.0


@pytest.mark.parametrize("bad", [None, 0, 6, 3.5, "x", float("nan")])
def test_blank_or_out_of_range_item_makes_it_incomplete(bad):
    values = [3] * 10
    values[4] = bad
    assert score_one(row(values)) is None


def test_summary_excludes_incomplete_and_needs_six():
    rows = [row([4, 2] * 5, f"P0{i}") for i in range(1, 6)] + [row([3] * 9 + [None], "P06")]
    s = summarise(pd.DataFrame(rows))
    assert s["complete"] == 5 and s["incomplete"] == 1
    assert s["mean"] == 75.0 and not s["enough_participants"] and not s["mean_meets_target"]


def test_target_judged_on_mean_and_ci_reported():
    rows = [row(v, f"P{i:02d}") for i, v in enumerate([[4, 2] * 5, [5, 1] * 5, [3] * 10, [4, 2] * 5,
                                                         [4, 1] * 5, [3, 2] * 5], start=1)]
    s = summarise(pd.DataFrame(rows))
    assert s["complete"] == 6 and s["mean_meets_target"]
    assert s["ci95"][0] < s["mean"] < s["ci95"][1]
    assert s["ci_lower_above_target"] == (s["ci95"][0] >= 68)


def test_duplicate_participant_refused():
    with pytest.raises(ValueError):
        summarise(pd.DataFrame([row([3] * 10, "P01"), row([3] * 10, "P01")]))
