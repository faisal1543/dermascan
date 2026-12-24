"""System Usability Scale scoring for the O4 study (DERM-31 / DERM-34).

Brooke (1996): ten items answered 1 (strongly disagree) to 5 (strongly agree). Odd items contribute
(response - 1) and even items (5 - response); the sum times 2.5 gives 0-100.

Pre-registered analysis (docs/usability/study-protocol.md):
- A questionnaire with any item blank or out of range is incomplete. It is counted and reported, and left out of
  the mean; nothing is imputed.
- Report n, the mean, the SD and a 95% t interval for the mean. The O4 target (mean >= 68, at least 6 completed
  questionnaires) is judged on the mean. The report also says whether the interval's lower bound is above 68, so a
  small sample is not read as stronger evidence than it is.

Usage: python -m usability.sus --responses results/usability/sus_responses.csv --out results/usability
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

ITEMS = [f"q{i}" for i in range(1, 11)]
TARGET, MIN_PARTICIPANTS = 68.0, 6
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 25: 2.060, 30: 2.042}


def t_quantile(df: int) -> float:
    if df in T975:
        return T975[df]
    lower = max(k for k in T975 if k <= df)
    return T975[lower] if df < 30 else 1.96 + (T975[30] - 1.96) * 30 / df  # conservative between table points


def score_one(responses: dict) -> float | None:
    """0-100, or None if any item is missing or not an integer from 1 to 5."""
    total = 0
    for i, item in enumerate(ITEMS, start=1):
        v = responses.get(item)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        if math.isnan(v) or v not in (1, 2, 3, 4, 5):
            return None
        total += (v - 1) if i % 2 == 1 else (5 - v)
    return total * 2.5


def summarise(df: pd.DataFrame) -> dict:
    if "participant" not in df.columns:
        raise ValueError("responses need a participant column (pseudonymous codes such as P01)")
    if df["participant"].duplicated().any():
        raise ValueError("a participant appears twice")
    scores = df.apply(lambda r: score_one(r.to_dict()), axis=1)
    done = scores.dropna()
    n = len(done)
    out = {"questionnaires": int(len(df)), "complete": n, "incomplete": int(scores.isna().sum()),
           "scores": {p: s for p, s in zip(df["participant"], scores) if s is not None},
           "target_mean": TARGET, "min_participants": MIN_PARTICIPANTS}
    if n:
        mean = float(done.mean())
        sd = float(done.std(ddof=1)) if n > 1 else None
        half = t_quantile(n - 1) * sd / math.sqrt(n) if n > 1 else None
        out |= {"mean": round(mean, 1), "sd": round(sd, 1) if sd is not None else None,
                "ci95": [round(mean - half, 1), round(mean + half, 1)] if half is not None else None,
                "enough_participants": n >= MIN_PARTICIPANTS,
                "mean_meets_target": n >= MIN_PARTICIPANTS and mean >= TARGET,
                "ci_lower_above_target": half is not None and n >= MIN_PARTICIPANTS and mean - half >= TARGET}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = summarise(pd.read_csv(a.responses))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "sus_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
