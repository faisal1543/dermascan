"""DERM-28: the out-of-scope image check that runs before any label is shown (proposal Section 3).

Two tests, in this order. Either one failing sets C1 `in_distribution` to false, and the reasoning
layer's gate G1 then returns `cannot_assess` ("cannot assess, refer").

1. Sharpness. Variance of the Laplacian on a grey copy of the image (short side 256 px). A blurred or
   out-of-focus photo has little edge energy. Threshold: `min_sharpness`.
2. Mahalanobis distance on the CNN's pooled features (Lee et al., 2018). One mean per class and one
   shared (tied) covariance, fitted on TRAIN features. Score = distance to the nearest class mean.
   Threshold: `threshold`. Entropy alone is not used, because a confident wrong answer on a photo of a
   cat has low entropy too.

Both thresholds are set on VALIDATION images by perception/fit_ood.py (pre-registered there), and the
check is then scored on a set of non-dermoscopic photos (data/README.md has the source and licence).

This module is numpy + Pillow only, so CI tests it. The feature extractor lives with the model
(perception/inference.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

SHARPNESS_SIDE = 256


# ---------------------------------------------------------------- sharpness
def sharpness(image: Image.Image) -> float:
    """Variance of the 4-neighbour Laplacian of a grey copy, short side resized to 256 px."""
    grey = image.convert("L")
    w, h = grey.size
    scale = SHARPNESS_SIDE / min(w, h)
    grey = grey.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    g = np.asarray(grey, dtype=np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


# ---------------------------------------------------------------- Mahalanobis
class Mahalanobis:
    """Class means + tied precision matrix. score() = squared distance to the nearest class mean."""

    def __init__(self, means: np.ndarray, precision: np.ndarray):
        self.means = np.asarray(means, dtype=np.float64)
        self.precision = np.asarray(precision, dtype=np.float64)

    @classmethod
    def fit(cls, features, labels, shrinkage: float = 0.01) -> "Mahalanobis":
        """Shrinkage adds `shrinkage` x mean variance to the diagonal, so the covariance stays invertible."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        classes = np.unique(y)
        means = np.stack([x[y == c].mean(axis=0) for c in classes])
        centred = x - means[np.searchsorted(classes, y)]
        cov = centred.T @ centred / len(x)
        cov += shrinkage * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        return cls(means, np.linalg.inv(cov))

    def score(self, features) -> np.ndarray:
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        d = x[:, None, :] - self.means[None, :, :]                      # (n, classes, dim)
        dist = np.einsum("ncd,de,nce->nc", d, self.precision, d)         # squared distances
        return dist.min(axis=1)


# ---------------------------------------------------------------- thresholds and reporting
def upper_threshold(val_scores, keep: float = 0.99) -> float:
    """Score above which an image is refused: the `keep` quantile of validation scores."""
    return float(np.quantile(np.asarray(val_scores, dtype=float), keep))


def lower_threshold(val_values, keep: float = 0.99) -> float:
    """Value below which an image is refused: the (1 - keep) quantile of validation values."""
    return float(np.quantile(np.asarray(val_values, dtype=float), 1 - keep))


def auroc(in_scores, out_scores) -> float:
    """P(score of an out-of-scope image > score of an in-scope image); ties count half."""
    a = np.asarray(in_scores, dtype=float)
    b = np.asarray(out_scores, dtype=float)
    ranks = np.concatenate([a, b]).argsort().argsort().astype(float) + 1
    allv = np.concatenate([a, b])
    for v in np.unique(allv):  # average ranks over ties
        tie = allv == v
        ranks[tie] = ranks[tie].mean()
    return float((ranks[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


# ---------------------------------------------------------------- the gate used at inference
class OodGate:
    """Runs the two tests on one image. Either part may be missing (None): that test is then skipped."""

    def __init__(self, maha: Mahalanobis | None = None, threshold: float | None = None,
                 min_sharpness: float | None = None, meta: dict | None = None):
        self.maha, self.threshold, self.min_sharpness = maha, threshold, min_sharpness
        self.meta = meta or {}

    def check(self, image: Image.Image, features=None) -> dict:
        """-> {in_distribution, ood_score, ood_reason}. ood_reason: null, "blurry" or "out_of_scope"."""
        score = None
        if self.maha is not None and features is not None:
            score = round(float(self.maha.score(features)[0]), 2)
        if self.min_sharpness is not None and sharpness(image) < self.min_sharpness:
            return {"in_distribution": False, "ood_score": score, "ood_reason": "blurry"}
        if score is not None and self.threshold is not None and score > self.threshold:
            return {"in_distribution": False, "ood_score": score, "ood_reason": "out_of_scope"}
        return {"in_distribution": True, "ood_score": score, "ood_reason": None}

    def save(self, path: str | Path) -> None:
        arrays = {"meta": np.array(json.dumps(self.meta | {
            "threshold": self.threshold, "min_sharpness": self.min_sharpness}))}
        if self.maha is not None:
            arrays |= {"means": self.maha.means, "precision": self.maha.precision}
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "OodGate":
        """Read a gate written by save(). Raises ValueError for anything that is not a complete, usable gate."""
        name = Path(path).name
        try:
            with np.load(path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            meta = json.loads(str(arrays["meta"]))
        except FileNotFoundError:
            raise
        except Exception as e:  # not a zip, truncated, pickled content, no meta, broken JSON
            raise ValueError(f"{name} is not a readable gate file ({type(e).__name__})") from e
        problems = []
        means, precision = arrays.get("means"), arrays.get("precision")
        threshold, min_sharpness = meta.pop("threshold", None), meta.pop("min_sharpness", None)
        if means is None or precision is None:
            problems.append("class means or precision matrix missing")
        else:
            if means.ndim != 2 or precision.shape != (means.shape[-1],) * 2:
                problems.append(f"shapes do not fit: means {means.shape}, precision {precision.shape}")
            if not all(np.issubdtype(a.dtype, np.floating) and np.isfinite(a).all() for a in (means, precision)):
                problems.append("means or precision are not finite numbers")
        for label, value in (("threshold", threshold), ("min_sharpness", min_sharpness)):
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                problems.append(f"{label} is missing or not a number")
        if problems:
            raise ValueError(f"{name} is not a usable gate: " + "; ".join(problems))
        return cls(Mahalanobis(means, precision), float(threshold), float(min_sharpness), meta)

    def check_fits(self, feature_size: int, model_version: str, member: str) -> None:
        """Raise unless this gate was fitted for the model that is about to use it."""
        problems = []
        if self.maha.means.shape[1] != feature_size:
            problems.append(f"it expects {self.maha.means.shape[1]} features, the model gives {feature_size}")
        for label, value in (("model_version", model_version), ("member", member)):
            if self.meta.get(label) not in (None, value):
                problems.append(f"it was fitted for {label} {self.meta[label]!r}, not {value!r}")
        if problems:
            raise ValueError("the out-of-scope gate does not belong to this model: " + "; ".join(problems))
