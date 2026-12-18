"""O5 review export (DERM-29 groundwork): overall and subgroup metrics on VALIDATION predictions, as one JSON.

    python -m perception.o5_review --inputs <folder> --out results/derm29_o5_review/O5_CHATGPT_REVIEW.json

<folder> holds the validation C1 CSVs (results/derm53_calibration/val_predictions_*.csv and the uncalibrated
DERM-14 file), val_split_lesion_ids.csv and calibration.json. Numpy/pandas only. Rows from any split other
than validation are refused (Ground rule 2). Nothing here tunes anything: thresholds are recomputed with the
pre-registered DERM-26 rule only to reproduce the O1 operating point, and are compared with selection.json.

Operating point: melanoma is predicted when P(mel) >= t (t = largest threshold with validation melanoma
recall >= 0.80, perception/select_model.py), otherwise the most likely other class. Argmax results are also
given for the whole set.

Minimum-count rules (not in the proposal; approved by the project lead on 18 Dec 2026, rationale in docs/test-protocol.md):
  - seven-class balanced accuracy is reported for a subgroup only when every class has >= MIN_CLASS_N images;
  - a melanoma-recall gap is computed only between groups with >= MIN_MEL_N melanomas;
  - an ECE gap only between groups with >= MIN_ECE_N images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from perception.calibration import expected_calibration_error
from perception.labels import CLASSES, MALIGNANT
from perception.metrics import wilson_interval
from perception.select_model import predict_with_threshold, tuned_mel_threshold

K = len(CLASSES)
MEL = CLASSES.index("mel")
MAL_IDX = [CLASSES.index(c) for c in MALIGNANT]
MIN_CLASS_N, MIN_MEL_N, MIN_ECE_N = 5, 10, 100
MIN_MEL_FLAG = 5  # set by the project lead, 18 Dec 2026
TOLERANCE_POINTS = 5.0  # O5: balanced-accuracy gap <= 5 points (proposal)
N_BOOT, SEED = 2000, 42
AGE_BANDS = ["<30", "30-59", "60+", "unknown"]

FILES = {
    "resnet18-baseline-none": ("val_predictions_resnet18-baseline-none.csv", True),
    "convnext-small-288-none": ("val_predictions_convnext-small-288-none.csv", True),
    "ensemble-top3": ("val_predictions_ensemble-top3.csv", True),
    "ensemble-all": ("val_predictions_ensemble-all.csv", True),
    "derm14-resnet18-uncalibrated": ("val_predictions_derm14-resnet18-uncalibrated.csv", False),
}


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def age_band(age) -> str:
    if age is None or (isinstance(age, float) and math.isnan(age)):
        return "unknown"
    return "<30" if age < 30 else ("30-59" if age < 60 else "60+")


# ------------------------------------------------------------------ metric primitives
def confusion(y, p) -> np.ndarray:
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def ba_from_cm(cm) -> float:
    n = cm.sum(axis=1)
    present = n > 0
    return float(np.mean(np.diag(cm)[present] / n[present])) if present.any() else math.nan


def prop(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"num": int(k), "den": int(n), "value": r4(k / n) if n else None,
            "ci95": [r4(lo), r4(hi)] if n else None, "ci_method": "Wilson score" if n else None}


def brier_multiclass(probs, y) -> float:
    onehot = np.eye(K)[y]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def classwise_ece(p, is_pos, n_bins: int = 15) -> float:
    """One-vs-rest ECE for one class: equal-width bins on P(class), |observed rate - mean P| weighted."""
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(is_pos[m].mean() - p[m].mean())
    return float(ece)


def auroc(score, pos) -> float | None:
    pos = np.asarray(pos, bool)
    a, b = score[~pos], score[pos]
    if len(a) == 0 or len(b) == 0:
        return None
    ranks = pd.Series(np.concatenate([a, b])).rank(method="average").to_numpy()
    return float((ranks[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


class Boot:
    """Lesion-grouped bootstrap indices, fixed per group so every model uses the same resamples."""

    def __init__(self, lesion_ids: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
        uniq, inv = np.unique(lesion_ids, return_inverse=True)
        self.members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        rng = np.random.default_rng(seed)
        self.samples = [np.concatenate([self.members[g] for g in rng.integers(0, len(uniq), len(uniq))])
                        for _ in range(n_boot)]

    def stat(self, fn) -> np.ndarray:
        return np.array([fn(idx) for idx in self.samples])


def ci(values) -> list | None:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    return [r4(np.percentile(v, 2.5)), r4(np.percentile(v, 97.5))] if len(v) else None


# ------------------------------------------------------------------ evaluation of one set of rows
def evaluate(y, probs, pred, idx_boot: Boot | None, full: bool, lesions=None) -> dict:
    cm = confusion(y, pred)
    n = cm.sum(axis=1)
    counts = {c: int(n[i]) for i, c in enumerate(CLASSES)}
    missing = [c for c in CLASSES if counts[c] == 0]
    small = [c for c in CLASSES if 0 < counts[c] < MIN_CLASS_N]
    ba_ok = not missing and not small
    out = {"n_images": int(len(y)), "class_counts": counts,
           "per_class_recall": {c: [int(cm[i, i]), int(n[i])] for i, c in enumerate(CLASSES)}}
    if ba_ok:
        out["balanced_accuracy_7class"] = r4(ba_from_cm(cm))
        if idx_boot is not None:
            out["balanced_accuracy_7class_ci95"] = ci(idx_boot.stat(lambda s: ba_from_cm(confusion(y[s], pred[s]))))
    else:
        out["balanced_accuracy_7class"] = None
        out["balanced_accuracy_7class_reason"] = (
            f"not meaningful: classes absent {missing}" if missing else "") + (
            ("; " if missing and small else "") + f"classes with fewer than {MIN_CLASS_N} images {small}" if small else "")
    is_mel, pred_mel = y == MEL, pred == MEL
    is_mal, pred_mal = np.isin(y, MAL_IDX), np.isin(pred, MAL_IDX)
    out["melanoma_sensitivity"] = prop(int((pred_mel & is_mel).sum()), int(is_mel.sum()))
    out["melanoma_specificity"] = prop(int((~pred_mel & ~is_mel).sum()), int((~is_mel).sum()))
    out["malignant_sensitivity"] = prop(int((pred_mal & is_mal).sum()), int(is_mal.sum()))
    out["malignant_specificity"] = prop(int((~pred_mal & ~is_mal).sum()), int((~is_mal).sum()))
    sens, spec = out["malignant_sensitivity"]["value"], out["malignant_specificity"]["value"]
    out["malignant_vs_benign_balanced_accuracy"] = r4((sens + spec) / 2) if sens is not None and spec is not None else None
    out["ece_top_label_15bins"] = r4(expected_calibration_error(probs, y))
    if idx_boot is not None and len(y) >= MIN_ECE_N:
        out["ece_top_label_ci95"] = ci(idx_boot.stat(lambda s: expected_calibration_error(probs[s], y[s])))
    out["brier_multiclass"] = r4(brier_multiclass(probs, y))
    out["brier_melanoma_binary"] = r4(float(((probs[:, MEL] - is_mel) ** 2).mean()))
    out["auroc_melanoma_p_mel"] = r4(auroc(probs[:, MEL], is_mel))
    out["ece_melanoma_one_vs_rest_15bins"] = r4(classwise_ece(probs[:, MEL], is_mel))
    n_mel = int(is_mel.sum())
    out["melanoma_count_flag"] = ("no melanomas" if n_mel == 0 else
                                  f"fewer than {MIN_MEL_FLAG} melanomas: too small for comparative interpretation"
                                  if n_mel < MIN_MEL_FLAG else None)
    if lesions is not None and n_mel:
        hit = pd.Series(pred_mel[is_mel]).groupby(np.asarray(lesions)[is_mel]).any()
        out["melanoma_sensitivity_lesion_level"] = prop(int(hit.sum()), int(len(hit)))
    if full:
        out["confusion_matrix_rows_true_cols_pred"] = cm.tolist()
        pc = {}
        for i, c in enumerate(CLASSES):
            tp, fn_, fp = int(cm[i, i]), int(n[i] - cm[i, i]), int(cm[:, i].sum() - cm[i, i])
            prec = tp / (tp + fp) if tp + fp else None
            rec = tp / n[i] if n[i] else None
            f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec == 0 or rec == 0 else None)
            pc[c] = {"support": int(n[i]), "tp": tp, "fp": fp, "fn": fn_, "precision": r4(prec), "recall": r4(rec),
                     "recall_ci95_wilson": [r4(v) for v in wilson_interval(tp, int(n[i]))], "f1": r4(f1)}
        out["per_class"] = pc
        out["ece_melanoma_one_vs_rest_15bins"] = r4(classwise_ece(probs[:, MEL], is_mel))
        p_mal = probs[:, MAL_IDX].sum(axis=1)
        out["ece_malignant_one_vs_rest_15bins"] = r4(classwise_ece(p_mal, is_mal))
        out["auroc_malignant_p_malignant"] = r4(auroc(p_mal, is_mal))
        if idx_boot is not None:
            out["auroc_melanoma_ci95"] = ci(idx_boot.stat(lambda s: auroc(probs[s, MEL], is_mel[s]) or np.nan))
    return out


# ------------------------------------------------------------------ main pipeline
def load(folder: Path):
    split = pd.read_csv(folder / "val_split_lesion_ids.csv")
    if set(split["split"]) != {"val"}:
        raise ValueError("split file contains non-validation rows (Ground rule 2)")
    frames, checks = {}, []
    ref_ids = None
    for name, (fname, calibrated) in FILES.items():
        df = pd.read_csv(folder / fname)
        df = df.merge(split[["image_id", "lesion_id", "dx"]].rename(columns={"dx": "dx_split"}),
                      on="image_id", how="left", validate="one_to_one")
        probs = df[[f"p_{c}" for c in CLASSES]].to_numpy(float)
        checks.append({"model": name, "file": fname, "calibrated": calibrated, "rows": int(len(df)),
                       "duplicate_image_ids": int(df.image_id.duplicated().sum()),
                       "rows_not_in_validation_split": int(df.lesion_id.isna().sum()),
                       "dx_disagrees_with_split_file": int((df.dx != df.dx_split).sum()),
                       "max_abs_row_sum_error": r4(float(np.abs(probs.sum(1) - 1).max())),
                       "nan_probabilities": int(np.isnan(probs).sum()),
                       "model_version": sorted(df.model_version.unique().tolist()),
                       "sha256": hashlib.sha256((folder / fname).read_bytes()).hexdigest()})
        if df.lesion_id.isna().any() or (df.dx != df.dx_split).any():
            raise ValueError(f"{fname}: rows outside the validation split or label mismatch")
        df = df.sort_values("image_id").reset_index(drop=True)
        ids = df.image_id.tolist()
        if ref_ids is None:
            ref_ids, ref_meta = ids, df[["age", "sex", "localization"]]
        elif ids != ref_ids or not df[["age", "sex", "localization"]].equals(ref_meta):
            raise ValueError(f"{fname}: different images or metadata from the first file")
        frames[name] = df
    return frames, checks


def build(folder: Path, selection_json: Path | None = None) -> dict:
    frames, checks = load(folder)
    base = next(iter(frames.values()))
    y = base.dx.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    lesions = base.lesion_id.to_numpy()
    attrs = {"age_band": base.age.map(age_band).to_numpy(),
             "sex": base.sex.fillna("unknown").to_numpy(),
             "body_site": base.localization.fillna("unknown").to_numpy(),
             "diagnosis": base.dx.to_numpy()}
    sel = json.loads(selection_json.read_text())["candidates"] if selection_json and selection_json.exists() else {}
    sel_key = {"resnet18-baseline-none": "resnet18-baseline|none", "convnext-small-288-none": "convnext-small-288|none",
               "ensemble-top3": "ensemble-top3|dihedral8", "ensemble-all": "ensemble-all|dihedral8"}

    boot_all = Boot(lesions)
    groups = {}
    for a, vals in attrs.items():
        order = AGE_BANDS if a == "age_band" else sorted(set(vals), key=lambda v: (v == "unknown", v))
        groups[a] = {}
        for g in order:
            idx = np.flatnonzero(vals == g)
            if len(idx):
                groups[a][g] = (idx, Boot(lesions[idx], seed=SEED + len(groups[a]) + 7 * len(groups)))

    overall, subgroup, gaps, thresholds = {}, {}, {}, {}
    for name, df in frames.items():
        probs = df[[f"p_{c}" for c in CLASSES]].to_numpy(float)
        t = tuned_mel_threshold(probs, y)
        pred = predict_with_threshold(probs, t)
        thresholds[name] = {"recomputed_from_csv": r4(t),
                            "selection_json": sel.get(sel_key.get(name, ""), {}).get("threshold"),
                            "selection_json_balanced_accuracy": r4(sel.get(sel_key.get(name, ""), {}).get("balanced_accuracy"))}
        ov = evaluate(y, probs, pred, boot_all, full=True, lesions=lesions)
        ov["n_lesions"] = int(len(np.unique(lesions)))
        am = probs.argmax(1)
        ov["argmax_operating_point"] = {"balanced_accuracy_7class": r4(ba_from_cm(confusion(y, am))),
                                        "melanoma_sensitivity": prop(int(((am == MEL) & (y == MEL)).sum()), int((y == MEL).sum())),
                                        "melanoma_specificity": prop(int(((am != MEL) & (y != MEL)).sum()), int((y != MEL).sum()))}
        overall[name] = ov
        subgroup[name], gaps[name] = {}, {}
        for a, gs in groups.items():
            subgroup[name][a] = {}
            for g, (idx, bt) in gs.items():
                yy, pp, pr = y[idx], probs[idx], pred[idx]
                res = evaluate(yy, pp, pr, bt if a != "diagnosis" else None, full=False, lesions=lesions[idx])
                res["n_lesions"] = int(len(np.unique(lesions[idx])))
                if a == "diagnosis":  # single true class: report call rates, not BA
                    for k in ("balanced_accuracy_7class", "balanced_accuracy_7class_reason", "malignant_vs_benign_balanced_accuracy",
                              "auroc_melanoma_p_mel", "class_counts"):
                        res.pop(k, None)
                    res["note"] = "one true class: BA, specificity for its own class and AUROC are undefined"
                    res["predicted_class_distribution"] = {c: int((pr == i).sum()) for i, c in enumerate(CLASSES)}
                subgroup[name][a][g] = res
            if a in ("age_band", "sex", "body_site"):
                gaps[name][a] = group_gaps(y, probs, pred, gs, lesions)
    return {"thresholds": thresholds, "checks": checks, "overall": overall, "subgroup": subgroup, "gaps": gaps,
            "group_sizes": {a: {g: {"n_images": int(len(idx)), "n_lesions": int(len(np.unique(lesions[idx]))),
                                    "class_counts": {c: int((y[idx] == i).sum()) for i, c in enumerate(CLASSES)}}
                                for g, (idx, _) in gs.items()} for a, gs in groups.items()}}


def group_gaps(y, probs, pred, gs, lesions=None) -> dict:
    """Between-group comparisons across eligible groups ('unknown' excluded).

    Two different things are reported and must not be confused:
      - abs_range: largest minus smallest value, with a bootstrap CI of that range. DESCRIPTIVE only (the range
        of a bootstrap sample is biased upward), never used as evidence of a disparity.
      - pairwise_signed: for every pair of eligible groups, first minus second (alphabetical), with a bootstrap
        CI. Use these for direction and for whether the data support a difference. No multiple-comparison
        correction is applied.
    Groups are resampled independently, each by its own lesions, with the same resamples for every metric."""
    known = {g: v for g, v in gs.items() if g != "unknown"}

    def metric_ba(idx):
        cm = confusion(y[idx], pred[idx])
        return ba_from_cm(cm) if (cm.sum(1) >= MIN_CLASS_N).all() else None

    def metric_mel(idx):
        m = y[idx] == MEL
        return (pred[idx][m] == MEL).mean() if m.sum() >= MIN_MEL_N else None

    def metric_ece(idx):
        return expected_calibration_error(probs[idx], y[idx]) if len(idx) >= MIN_ECE_N else None

    def metric_mel_ece(idx):
        return classwise_ece(probs[idx, MEL], y[idx] == MEL) if len(idx) >= MIN_ECE_N else None

    def metric_malba(idx):
        mal = np.isin(y[idx], MAL_IDX)
        pm = np.isin(pred[idx], MAL_IDX)
        if mal.sum() < MIN_MEL_N or (~mal).sum() < MIN_MEL_N:
            return None
        return ((pm & mal).sum() / mal.sum() + (~pm & ~mal).sum() / (~mal).sum()) / 2

    out = {}
    for label, fn, rule in (
            ("balanced_accuracy_7class", metric_ba, f"groups with every class >= {MIN_CLASS_N} images"),
            ("melanoma_sensitivity", metric_mel, f"groups with >= {MIN_MEL_N} melanomas"),
            ("malignant_vs_benign_balanced_accuracy", metric_malba, f"groups with >= {MIN_MEL_N} malignant and benign images"),
            ("ece_top_label", metric_ece, f"groups with >= {MIN_ECE_N} images"),
            ("ece_melanoma_one_vs_rest", metric_mel_ece, f"groups with >= {MIN_ECE_N} images")):
        vals = {g: fn(idx) for g, (idx, _) in known.items()}
        elig = {g: v for g, v in vals.items() if v is not None}
        entry = {"eligibility_rule": rule, "eligible_groups": sorted(elig), "excluded_groups": sorted(set(vals) - set(elig))}
        if len(elig) < 2:
            entry |= {"gap_points": None, "reason": "fewer than two eligible groups"}
            out[label] = entry
            continue
        n_b = min(len(known[g][1].samples) for g in elig)
        boot = {g: np.array([(lambda v: np.nan if v is None else v)(fn(known[g][0][known[g][1].samples[b]]))
                             for b in range(n_b)]) for g in elig}
        hi_g, lo_g = max(elig, key=elig.get), min(elig, key=elig.get)
        stacked = np.vstack([boot[g] for g in elig])
        enough = np.isnan(stacked).sum(0) <= len(elig) - 2
        ranges = np.full(stacked.shape[1], np.nan)
        if enough.any():
            ranges[enough] = np.nanmax(stacked[:, enough], 0) - np.nanmin(stacked[:, enough], 0)
        entry |= {"highest": {"group": hi_g, "value": r4(elig[hi_g])}, "lowest": {"group": lo_g, "value": r4(elig[lo_g])},
                  "abs_range_points": r4(100 * (elig[hi_g] - elig[lo_g])),
                  "abs_range_ci95_points": [r4(100 * v) for v in ci(ranges)],
                  "abs_range_note": "descriptive only: the bootstrap range is biased upward; not evidence of a disparity",
                  "all_group_values": {g: r4(v) for g, v in elig.items()}}
        pairs = []
        names = sorted(elig)
        for i, g1 in enumerate(names):
            for g2 in names[i + 1:]:
                c = ci(boot[g1] - boot[g2])
                pairs.append({"definition": f"{g1} minus {g2}", "points": r4(100 * (elig[g1] - elig[g2])),
                              "ci95_points": [r4(100 * v) for v in c], "ci_excludes_zero": bool(c[0] > 0 or c[1] < 0),
                              "ci_within_tolerance": bool(-TOLERANCE_POINTS <= 100 * c[0] and 100 * c[1] <= TOLERANCE_POINTS)
                              if label == "balanced_accuracy_7class" else None})
        entry["pairwise_signed"] = pairs
        out[label] = entry
    if lesions is not None:  # lesion-level melanoma sensitivity: a melanoma lesion is caught if any image is
        hits = {}
        for g, (idx, _) in known.items():
            m = y[idx] == MEL
            if m.any():
                h = pd.Series(pred[idx][m] == MEL).groupby(lesions[idx][m]).any().to_numpy()
                if len(h) >= MIN_MEL_N:
                    hits[g] = h
        entry = {"eligibility_rule": f"groups with >= {MIN_MEL_N} melanoma lesions", "eligible_groups": sorted(hits)}
        if len(hits) >= 2:
            rng = np.random.default_rng(SEED)
            boot = {g: np.array([rng.choice(h, len(h)).mean() for _ in range(N_BOOT)]) for g, h in hits.items()}
            names = sorted(hits)
            entry["values"] = {g: [int(h.sum()), int(len(h)), r4(h.mean())] for g, h in hits.items()}
            entry["pairwise_signed"] = []
            for i, g1 in enumerate(names):
                for g2 in names[i + 1:]:
                    c = ci(boot[g1] - boot[g2])
                    entry["pairwise_signed"].append({"definition": f"{g1} minus {g2}",
                                                     "points": r4(100 * (hits[g1].mean() - hits[g2].mean())),
                                                     "ci95_points": [r4(100 * v) for v in c],
                                                     "ci_excludes_zero": bool(c[0] > 0 or c[1] < 0)})
        else:
            entry["reason"] = "fewer than two eligible groups"
        out["melanoma_sensitivity_lesion_level"] = entry
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--selection", type=Path, default=Path("results/derm26_selection/selection.json"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    res = build(args.inputs, args.selection)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
