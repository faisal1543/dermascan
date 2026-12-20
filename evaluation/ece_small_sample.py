"""Illustration only: how large 15-bin top-label ECE comes out for a PERFECTLY calibrated model at small n.

Used to explain the protocol's 100-image ECE minimum (docs/test-protocol.md section 4). It shows the direction and
rough size of the small-sample bias under one set of assumptions. It does not show that 100 images are enough.

Assumptions: confidences uniform on [0.3, 1]; each prediction correct with probability equal to its confidence
(perfect calibration); 15 equal-width bins as in perception.calibration; 400 repeats; seed 0.

    python -m evaluation.ece_small_sample
"""
from __future__ import annotations

import numpy as np

SIZES, REPEATS, SEED = (30, 50, 100, 200, 500, 1000), 400, 0


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (conf > lo) & (conf <= hi)
        if b.any():
            total += b.mean() * abs(correct[b].mean() - conf[b].mean())
    return total


def simulate(sizes=SIZES, repeats=REPEATS, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        vals = []
        for _ in range(repeats):
            conf = rng.uniform(0.3, 1.0, n)
            vals.append(ece(conf, rng.random(n) < conf))
        out[n] = (float(np.mean(vals)), float(np.percentile(vals, 95)))
    return out


if __name__ == "__main__":
    for n, (mean, p95) in simulate().items():
        print(f"n = {n:5d}: mean ECE {mean:.3f}, 95th percentile {p95:.3f} (true ECE 0)")
