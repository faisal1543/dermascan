"""The measures the protocol promises beyond the basic counts (docs/test-protocol.md, section 4).

Pure functions on the outcome table of evaluation.score.assemble. The same rule holds everywhere: an image that was
refused, failed or missing is never correct and never urgent, and it stays in every denominator. Calibration, Brier
scores and AUROC need probabilities, so they use assessed images only and say how many that is.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from perception.calibration import expected_calibration_error
from perception.o5_review import (AGE_BANDS, MAL_IDX, MEL, MIN_CLASS_N, MIN_ECE_N, MIN_MEL_FLAG, MIN_MEL_N,
                                  TOLERANCE_POINTS, age_band, auroc, classwise_ece)
from reasoning.compare_baselines import matched_threshold, rematched_bootstrap
from reasoning.fuzzy import CLASSES, MALIGNANT

PROB_COLS = [f"p_{c}" for c in CLASSES]
K = len(CLASSES)
BASELINES = Path(__file__).resolve().parent / "baselines.json"


def r4(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def truth(df: pd.DataFrame) -> np.ndarray:
    return df["dx"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


class LesionBoot:
    """Resamples whole lesions; `draw(k)` gives how often each image counts in resample k."""

    def __init__(self, lesions, n_boot: int, seed: int):
        codes, uniq = pd.factorize(np.asarray(lesions))
        self.codes, self.n, self.n_boot = codes, len(uniq), n_boot
        self.rng = np.random.default_rng(seed)

    def indices(self):
        order = np.argsort(self.codes, kind="stable")
        starts = np.searchsorted(self.codes[order], np.arange(self.n + 1))
        for _ in range(self.n_boot):
            picks = self.rng.integers(0, self.n, self.n)
            yield np.concatenate([order[starts[g]:starts[g + 1]] for g in picks])


def interval(values) -> list | None:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    return [r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))] if len(v) else None


# --- O1 ------------------------------------------------------------------------------------------------

def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    """Rows: true class. Columns: the seven classes, then images that got no prediction."""
    cols = [*CLASSES, "not_assessed"]
    table = np.zeros((K, K + 1), int)
    np.add.at(table, (y, np.where(pred < 0, K, pred)), 1)
    return {"rows_true": list(CLASSES), "columns_predicted": cols, "counts": table.tolist()}


def f1_scores(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for c, name in enumerate(CLASSES):
        tp = int(((y == c) & (pred == c)).sum())
        wrong = int((y == c).sum() + (pred == c).sum() - 2 * tp)
        out[name] = r4(2 * tp / (2 * tp + wrong)) if tp + wrong else None
    return out


def probability_quality(df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Calibration, Brier scores and melanoma AUROC on assessed images, with lesion-bootstrap intervals."""
    a = (df["status"] == "assessed").to_numpy()
    if not a.any():
        return {"images": 0}
    p, y = df.loc[a, PROB_COLS].to_numpy(float), truth(df)[a]
    mel, mal = y == MEL, np.isin(y, MAL_IDX)
    p_mal = p[:, MAL_IDX].sum(1)
    onehot = np.eye(K)[y]
    fns = {
        "ece_top_label_15_bins": lambda s: expected_calibration_error(p[s], y[s]),
        "ece_melanoma_one_vs_rest": lambda s: classwise_ece(p[s, MEL], mel[s]),
        "ece_malignant_one_vs_rest": lambda s: classwise_ece(p_mal[s], mal[s]),
        "brier_seven_class": lambda s: ((p[s] - onehot[s]) ** 2).sum(1).mean(),
        "brier_melanoma": lambda s: ((p[s, MEL] - mel[s]) ** 2).mean(),
        "brier_malignant": lambda s: ((p_mal[s] - mal[s]) ** 2).mean(),
        "auroc_melanoma": lambda s: auroc(p[s, MEL], mel[s]),
    }
    everything = np.arange(len(y))
    draws = {k: [] for k in fns}
    for idx in LesionBoot(df.loc[a, "lesion_id"], n_boot, seed).indices():
        for k, fn in fns.items():
            draws[k].append(fn(idx))
    out = {k: {"value": r4(fn(everything)), "ci95": interval(draws[k])} for k, fn in fns.items()}
    return out | {"images": int(a.sum()), "note": "assessed images only",
                  "mean_p_melanoma": r4(p[:, MEL].mean()), "melanoma_share": r4(mel.mean())}


# --- O2 baselines -----------------------------------------------------------------------------------------

def triage_baselines(df: pd.DataFrame, urgent: pd.Series, n_boot: int, seed: int) -> dict:
    """Argmax, and a P(melanoma) threshold matched to the rules' melanoma recall and fixed from validation.

    The gate comes first for every method, so an image it refused is urgent for none of them."""
    is_mel, benign = df["dx"] == "mel", ~df["dx"].isin(MALIGNANT)
    ok = df["status"] == "assessed"
    p_mel = df["p_mel"].astype(float).where(ok, -np.inf)
    top = pd.Series(False, index=df.index)
    top[ok] = np.isin(df.loc[ok, PROB_COLS].to_numpy(float).argmax(1), MAL_IDX)
    fixed = json.loads(BASELINES.read_text(encoding="utf-8"))["p_mel_cutoff_validation"]
    k = int((urgent & is_mel).sum())
    matched = matched_threshold(p_mel, is_mel, k) if k else np.inf
    count = lambda flag: {"melanoma_urgent": [int((flag & is_mel).sum()), int(is_mel.sum())],
                          "benign_urgent": [int((flag & benign).sum()), int(benign.sum())]}
    return {
        "rules": count(urgent), "argmax": count(top),
        "threshold_matched": count(p_mel >= matched) | {"cutoff": r4(matched)},
        "threshold_from_validation": count(p_mel >= fixed) | {"cutoff": fixed},
        "benign_urgent_rules_minus_matched_threshold":
            rematched_bootstrap(urgent, p_mel.replace(-np.inf, 0.0), is_mel, benign, df["lesion_id"], n_boot, seed, ok),
        "reading": "O2 asks for fewer benign urgent than the threshold at equal melanoma recall. That is shown only if "
                   "the whole interval is below 0. Argmax is a side-by-side figure: equal recall cannot be arranged."}


# --- O5 subgroups --------------------------------------------------------------------------------------------

def balanced_accuracy(y, pred) -> float | None:
    n = np.bincount(y, minlength=K)
    if (n < MIN_CLASS_N).any():
        return None
    return float(np.mean([(pred[y == c] == c).mean() for c in range(K)]))


def subgroups(df: pd.DataFrame, pred: np.ndarray, wilson, n_boot: int, seed: int) -> dict:
    """Balanced accuracy, melanoma sensitivity and calibration by sex, age band and (exploratory) body site.

    The approved minimum counts decide what is computable (protocol section 4). Refused images count as wrong."""
    y, lesions = truth(df), df["lesion_id"].to_numpy()
    assessed = (df["status"] == "assessed").to_numpy()
    p = df[PROB_COLS].to_numpy(float) if set(PROB_COLS) <= set(df.columns) else None
    attrs = {"sex": (df["sex"].fillna("unknown"), None), "age_band": (df["age"].map(age_band), AGE_BANDS),
             "body_site": (df["localization"].fillna("unknown"), None)}
    out = {}
    for attr, (values, order) in attrs.items():
        values = values.to_numpy()
        groups, res = [g for g in (order or sorted(set(values))) if (values == g).any()], {}
        for g in groups:
            m = values == g
            mel = m & (y == MEL)
            hit = pred[mel] == MEL
            by = pd.Series(hit).groupby(lesions[mel]).any()
            a = m & assessed
            res[g] = {
                "images": int(m.sum()), "lesions": int(len(set(lesions[m]))),
                "class_counts": {c: int((y[m] == i).sum()) for i, c in enumerate(CLASSES)},
                "balanced_accuracy": r4(v) if (v := balanced_accuracy(y[m], pred[m])) is not None else None,
                "balanced_accuracy_note": None if v is not None else f"not computable: a class has under {MIN_CLASS_N} images",
                "melanoma_sensitivity_image": wilson(int(hit.sum()), int(mel.sum())),
                "melanoma_sensitivity_lesion_any_image": wilson(int(by.sum()), int(len(by))),
                "melanoma_flag": "fewer than 5 melanomas: too small to compare" if mel.sum() < MIN_MEL_FLAG else None,
                "ece_top_label": r4(expected_calibration_error(p[a], y[a])) if a.sum() >= MIN_ECE_N else None,
                "refused": int((df["status"].to_numpy()[m] == "cannot_assess").sum())}
        out[attr] = {"groups": res, "exploratory": attr == "body_site",
                     "gaps": gaps(y, pred, lesions, values, [g for g in groups if g != "unknown"], n_boot, seed)}
    return out


def reading(ci: list | None) -> str:
    """Protocol section 4: the pre-registered words for a signed difference in points."""
    if ci is None:
        return "inconclusive"
    if ci[0] > 0 or ci[1] < 0:
        return "evidence of a difference"
    if -TOLERANCE_POINTS <= ci[0] and ci[1] <= TOLERANCE_POINTS:
        return "evidence within tolerance"
    return "inconclusive"


def gaps(y, pred, lesions, values, groups, n_boot: int, seed: int) -> dict:
    def sensitivity(yy, pp):
        m = yy == MEL
        return float((pp[m] == MEL).mean()) if m.sum() >= MIN_MEL_N else None

    out = {}
    for name, fn in (("balanced_accuracy", balanced_accuracy), ("melanoma_sensitivity", sensitivity)):
        point = {g: fn(y[values == g], pred[values == g]) for g in groups}
        able = [g for g in groups if point[g] is not None]
        draws = {}
        for k, g in enumerate(able):
            rows = np.flatnonzero(values == g)
            draws[g] = [np.nan if (v := fn(y[rows[i]], pred[rows[i]])) is None else v
                        for i in LesionBoot(lesions[rows], n_boot, seed + k).indices()]
        pairs = []
        for i, g in enumerate(able):
            for h in able[i + 1:]:
                ci = interval(100 * (np.array(draws[g]) - np.array(draws[h])))
                pairs.append({"difference": f"{g} minus {h}", "points": r4(100 * (point[g] - point[h])), "ci95": ci,
                              "reading": reading(ci)})
        out[name] = {"comparable_groups": able, "not_comparable": [g for g in groups if g not in able], "pairs": pairs,
                     "reading": None if pairs else "inconclusive: fewer than two groups meet the minimum counts"}
    return out
