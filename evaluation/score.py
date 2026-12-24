"""DERM-32 scoring stage: O1, O2, coverage and calibration from one per-image outcome table.

Input: a CSV with one row per image of the split. It holds the C1 columns (p_<class>, p_malignant, entropy,
model_version, age, sex, localization) and, optionally, `status` and the C2 `urgency`. `evaluation.predict`
writes this file on the live path. A validation C1 CSV from the offline pipeline also works: with no `status`
column every row is "assessed", and with no `urgency` column the frozen rule file is applied here.

Counting rules (docs/test-protocol.md section 3, evaluation/o2_definition.json):
- Every image of the split is in every primary denominator. An image with no row counts as `missing` and is
  scored like a technical failure. Duplicate rows, rows from another split and invalid probabilities on an
  assessed row stop the run with an error: they are pipeline defects, and must never be miscounted quietly.
- O1: refused, failed and missing images are never correct. The assessed subset is reported as secondary only.
- O2: each image gets urgent/referred flags from its status (see the definition file). The flags are then counted
  three ways: per image; per lesion, where any image qualifies; and per lesion, where all images must qualify.
  The definition file names the primary rule and its approval status, and the report prints that status beside
  the primary figure.

The rest of protocol section 4 is in evaluation/measures.py: F1, confusion matrix, melanoma specificity and AUROC,
calibration and Brier scores with intervals, the triage baselines, and the O5 subgroups.

Usage (validation dry run):
    python -m evaluation.score --split val --predictions <val C1/C2 csv> --mel-threshold 0.418356 --out results/...
The test split additionally needs --confirm "<CONFIRM_PHRASE>" and a recorded approval (evaluation/guard.py). It also
checks the freeze manifest and scores only the finished output of evaluation.predict. All results are computed before
the scoring stage is marked as used, so a mistyped option or a crash costs nothing (audit finding N1).

Exit code: 0 when every image was processed, 2 when images failed or are missing (they still count as failures).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import measures
from evaluation.freeze import verify
from evaluation.guard import (MANIFEST, O2_DEFINITION, ROOT, SPLITS, TEST_RUN, check_test_authorised, claim_run,
                              sha256_file, split_rows)
from perception.calibration import expected_calibration_error
from perception.metrics import wilson_interval
from reasoning.fuzzy import ACTIVE_RULES, CLASSES, TriageEngine

PROB_COLS = [f"p_{c}" for c in CLASSES]
MEL = CLASSES.index("mel")
STATUSES = ("assessed", "cannot_assess", "technical_failure", "invalid_input", "missing")
N_BOOT, SEED = 2000, 42
REFUSAL_LIMIT = 0.05  # Maged's pre-set limit (DERM-32, 18 Dec): above it, report the gate as not carrying over


class ScoringError(ValueError):
    pass


# --- loading and checks ---------------------------------------------------------------------------

def load_outcomes(predictions: Path, split: str, splits: Path = SPLITS, confirm: str | None = None,
                  rules: Path | None = None, **guard_paths) -> pd.DataFrame:
    truth = pd.DataFrame(split_rows(split, splits, confirm, **guard_paths))  # the seal is checked here
    pred = pd.read_csv(predictions)
    return assemble(truth, pred, rules)


def assemble(truth: pd.DataFrame, pred: pd.DataFrame, rules: Path | None = None) -> pd.DataFrame:
    """Join predictions to the split's ground truth and validate. Pure function (tests use it directly)."""
    if "image_id" not in pred.columns:
        raise ScoringError("predictions have no image_id column")
    dup = pred["image_id"][pred["image_id"].duplicated()].unique().tolist()
    if dup:
        raise ScoringError(f"{len(dup)} images have more than one prediction row, e.g. {dup[:3]}")
    extra = sorted(set(pred["image_id"]) - set(truth["image_id"]))
    if extra:
        raise ScoringError(f"{len(extra)} prediction rows are not images of this split, e.g. {extra[:3]}")
    pred = pred.drop(columns=[c for c in ("lesion_id", "split") if c in pred.columns])
    if "dx" in pred.columns:
        clash = pred.merge(truth[["image_id", "dx"]], on="image_id", suffixes=("", "_truth"))
        bad = clash.loc[clash["dx"] != clash["dx_truth"], "image_id"].tolist()
        if bad:
            raise ScoringError(f"{len(bad)} rows disagree with splits.csv on dx, e.g. {bad[:3]}")
        pred = pred.drop(columns=["dx"])
    df = truth.merge(pred, on="image_id", how="left", validate="one_to_one", indicator=True)
    if "status" not in df.columns:
        df["status"] = np.where(df["_merge"] == "both", "assessed", "missing")
        if "urgency" in df.columns:
            df.loc[df["urgency"] == "cannot_assess", "status"] = "cannot_assess"
    df.loc[df["_merge"] == "left_only", "status"] = "missing"
    df = df.drop(columns="_merge")
    unknown = sorted(set(df["status"]) - set(STATUSES))
    if unknown:
        raise ScoringError(f"unknown status values {unknown}")

    assessed = df["status"] == "assessed"
    if assessed.any():
        missing_cols = [c for c in PROB_COLS if c not in df.columns]
        if missing_cols:
            raise ScoringError(f"assessed rows need {missing_cols}")
        p = df.loc[assessed, PROB_COLS].to_numpy(dtype=float)
        bad = ~np.isfinite(p).all(1) | (p < 0).any(1) | (p > 1).any(1) | (np.abs(p.sum(1) - 1) > 1e-3)
        if bad.any():
            ids = df.loc[assessed, "image_id"].to_numpy()[bad].tolist()
            raise ScoringError(f"{len(ids)} assessed rows have invalid probabilities, e.g. {ids[:3]}")
    if "urgency" not in df.columns or df.loc[assessed, "urgency"].isna().any():
        if rules is None:
            raise ScoringError("no C2 urgency in the predictions: pass --rules to apply the frozen rule file")
        engine = TriageEngine(rules)
        urg = df.get("urgency", pd.Series(index=df.index, dtype=object)).astype(object)
        for i in df.index[assessed & urg.isna()]:
            rec = df.loc[i].to_dict()
            urg[i] = engine.assess(rec, age=rec.get("age"), site=rec.get("localization"))["urgency"]
        df["urgency"] = urg
        df.attrs["rules_version"] = engine.version
    df.loc[df["status"] == "cannot_assess", "urgency"] = "cannot_assess"
    bad_urg = df.loc[assessed, "urgency"]
    if (bad_urg == "cannot_assess").any() or not bad_urg.isin(["urgent", "routine", "monitor"]).all():
        raise ScoringError("assessed rows must have urgency urgent, routine or monitor")
    return df.reset_index(drop=True)


# --- statistics -----------------------------------------------------------------------------------

def wilson(k: int, n: int) -> dict:
    lo, hi = wilson_interval(int(k), int(n))
    k, n = int(k), int(n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)] if n else None}


def flags(df: pd.DataFrame, definition: dict) -> pd.DataFrame:
    """Per-image urgent and referred flags under the definition's outcome rules."""
    out = pd.DataFrame(index=df.index)
    urgent = df["urgency"].eq("urgent")
    referred = df["urgency"].isin(["urgent", "routine"])
    for status, rule in definition["outcomes"].items():
        m = df["status"] == status
        urgent[m] = bool(rule["urgent"])
        referred[m] = bool(rule["referred"])
    out["urgent"], out["referred"] = urgent.astype(bool), referred.astype(bool)
    return out


def count_three_ways(hit: pd.Series, lesions: pd.Series, mask: pd.Series) -> dict:
    h, g = hit[mask], lesions[mask]
    by = h.groupby(g)
    return {"image": wilson(h.sum(), len(h)),
            "lesion_any_image": wilson(by.any().sum(), by.ngroups),
            "lesion_all_images": wilson(by.all().sum(), by.ngroups)}


def o2(df: pd.DataFrame, definition: dict) -> dict:
    f = flags(df, definition)
    res = {}
    for name, crit in definition["criteria"].items():
        mask = df["dx"].isin(crit["classes"])
        hit = f["urgent"] if crit["positive_urgency"] == ["urgent"] else f["referred"]
        counts = count_three_ways(hit, df["lesion_id"], mask)
        refused = (df["status"] == "cannot_assess") & mask
        counts["refused_images_counted_as_" + ("urgent" if crit["positive_urgency"] == ["urgent"] else "referred")] = \
            int((refused & hit).sum())
        counts["refused_images"] = int(refused.sum())
        counts["lesions_with_a_refused_image"] = int(df.loc[refused, "lesion_id"].nunique())
        assessed = mask & (df["status"] == "assessed")
        counts["assessed_images_only"] = wilson(hit[assessed].sum(), assessed.sum())  # secondary, never the headline
        primary = counts[definition["primary"]]
        res[name] = counts | {
            "target": crit["target"],
            "primary": definition["primary"],
            "primary_definition_status": definition["status"],
            "primary_point_meets_target": primary["rate"] is not None and primary["rate"] >= crit["target"],
            "primary_ci_lower_meets_target": primary["ci95"] is not None and primary["ci95"][0] >= crit["target"]}
    benign = ~df["dx"].isin(definition["criteria"]["malignant_referred"]["classes"])
    res["benign_urgent"] = count_three_ways(f["urgent"], df["lesion_id"], benign)
    res["benign_referred"] = count_three_ways(f["referred"], df["lesion_id"], benign)
    return res


def predictions_o1(df: pd.DataFrame, mel_threshold: float) -> np.ndarray:
    """Class index per image at the frozen operating point; -1 (never correct) when not assessed."""
    pred = np.full(len(df), -1)
    a = (df["status"] == "assessed").to_numpy()
    if a.any():
        p = df.loc[a, PROB_COLS].to_numpy(dtype=float)
        others = p.copy()
        others[:, MEL] = -1
        cls = others.argmax(1)
        cls[p[:, MEL] >= mel_threshold] = MEL
        pred[a] = cls
    return pred


def recalls(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.array([(pred[y == c] == c).mean() if (y == c).any() else np.nan for c in range(len(CLASSES))])


def lesion_bootstrap(y, pred, lesions, n_boot=N_BOOT, seed=SEED) -> dict:
    """Percentile CIs for BA and melanoma recall, resampling lesions (all images of a lesion together)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(lesions)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    ba, mel = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        r = recalls(y[idx], pred[idx])
        ba.append(np.nanmean(r))
        mel.append(r[MEL])
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    return {"balanced_accuracy_ci95": q(ba), "mel_recall_ci95": q(mel), "resamples": n_boot, "seed": seed}


def o1(df: pd.DataFrame, mel_threshold: float, n_boot: int = N_BOOT) -> dict:
    y = df["dx"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    pred = predictions_o1(df, mel_threshold)
    r = recalls(y, pred)
    per_class = []
    for c, name in enumerate(CLASSES):
        n_c, tp = int((y == c).sum()), int(((y == c) & (pred == c)).sum())
        n_pred = int((pred == c).sum())
        per_class.append({"class": name, "recall": wilson(tp, n_c),
                          "precision": wilson(tp, n_pred) if n_pred else None})
    a = (df["status"] == "assessed").to_numpy()
    sub = recalls(y[a], pred[a]) if a.any() else np.full(len(CLASSES), np.nan)
    others = y != MEL
    return {"mel_threshold": mel_threshold,
            "confusion_matrix": measures.confusion(y, pred), "f1": measures.f1_scores(y, pred),
            "mel_specificity": wilson(int((others & (pred >= 0) & (pred != MEL)).sum()), int(others.sum())),
            "balanced_accuracy": round(float(np.nanmean(r)), 4),
            "mel_recall": wilson(int(((y == MEL) & (pred == MEL)).sum()), int((y == MEL).sum())),
            "targets": {"balanced_accuracy": 0.75, "mel_recall": 0.75},
            "per_class": per_class,
            "lesion_bootstrap": lesion_bootstrap(y, pred, df["lesion_id"].to_numpy(), n_boot),
            "secondary_assessed_subset": {"images": int(a.sum()),
                                          "balanced_accuracy": round(float(np.nanmean(sub)), 4)
                                          if a.any() else None}}


def calibration(df: pd.DataFrame) -> dict:
    a = df["status"] == "assessed"
    if not a.any():
        return {"ece_top_label_15_bins": None, "images": 0}
    p = df.loc[a, PROB_COLS].to_numpy(dtype=float)
    y = df.loc[a, "dx"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return {"ece_top_label_15_bins": round(expected_calibration_error(p, y), 4), "images": int(a.sum()),
            "target": 0.10, "note": "assessed images only (protocol section 3)"}


def age_band(age) -> str:
    try:
        a = float(age)
    except (TypeError, ValueError):
        return "unknown"
    if math.isnan(a):
        return "unknown"
    return "under 30" if a < 30 else "30-59" if a < 60 else "60 and over"


def coverage(df: pd.DataFrame) -> dict:
    """Outcome counts overall and per class; refusal rate by class and subgroup (Maged's three checks)."""
    refused = df["status"] == "cannot_assess"
    out = {"by_status": {s: int((df["status"] == s).sum()) for s in STATUSES},
           "refusal_rate": wilson(refused.sum(), len(df)),
           "refusal_rate_by_class": {c: wilson(refused[df["dx"] == c].sum(), (df["dx"] == c).sum())
                                     for c in CLASSES}}
    out["refusals_above_limit"] = bool(out["refusal_rate"]["rate"] > REFUSAL_LIMIT)
    out["refusal_limit"] = REFUSAL_LIMIT
    mel_rate = out["refusal_rate_by_class"]["mel"]["rate"] or 0.0
    out["melanoma_refused_more_than_overall"] = bool(mel_rate > out["refusal_rate"]["rate"])
    if "ood_reason" in df.columns:
        out["refusals_by_reason"] = {str(k): int(v) for k, v in df.loc[refused, "ood_reason"].value_counts().items()}
    groups = {}
    for col, key in (("sex", "sex"), ("age", "age_band"), ("localization", "body_site")):
        if col in df.columns:
            g = df[col].map(age_band) if col == "age" else df[col].fillna("unknown")
            groups[key] = {str(v): wilson(refused[g == v].sum(), (g == v).sum()) for v in sorted(g.unique())}
    out["refusal_rate_by_subgroup"] = groups
    return out


# --- run --------------------------------------------------------------------------------------------

def score(df: pd.DataFrame, definition: dict, mel_threshold: float, n_boot: int = N_BOOT) -> dict:
    res = {"images": int(len(df)), "lesions": int(df["lesion_id"].nunique()),
           "coverage": coverage(df), "o1": o1(df, mel_threshold, n_boot), "o2": o2(df, definition),
           "o5_calibration": calibration(df),
           "probability_quality": measures.probability_quality(df, n_boot, SEED),
           "o2_baselines": measures.triage_baselines(df, flags(df, definition)["urgent"], n_boot, SEED)}
    if {"age", "sex", "localization"} <= set(df.columns):
        res["o5_subgroups"] = measures.subgroups(df, predictions_o1(df, mel_threshold), wilson, n_boot, SEED)
    return res


REQUIRED = ("coverage", "o1", "o2", "o5_calibration", "probability_quality", "o2_baselines", "o5_subgroups")


def missing_measures(res: dict) -> list[str]:
    """Promised results that are absent. The test split is not scored while anything is listed here."""
    gone = [k for k in REQUIRED if not res.get(k)]
    gone += [f"o1.{k}" for k in ("confusion_matrix", "f1", "mel_specificity", "per_class", "lesion_bootstrap")
             if not res.get("o1", {}).get(k)]
    gone += [f"probability_quality.{k}" for k in ("ece_top_label_15_bins", "ece_melanoma_one_vs_rest", "brier_seven_class",
                                                  "auroc_melanoma") if not res.get("probability_quality", {}).get(k)]
    return gone


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def pct(r: dict) -> str:
    return f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']}; 95% CI {100 * r['ci95'][0]:.1f}-{100 * r['ci95'][1]:.1f})"


def more_lines(res: dict) -> list[str]:
    q, b, out = res["probability_quality"], res["o2_baselines"], []
    if q["images"]:
        show = lambda k: f"{q[k]['value']} (95% CI {q[k]['ci95'][0]} to {q[k]['ci95'][1]})"
        out += [f"**Probability quality** ({q['images']:,} assessed images). ECE: top class {show('ece_top_label_15_bins')}, "
                f"melanoma {show('ece_melanoma_one_vs_rest')}, malignant {show('ece_malignant_one_vs_rest')}. Brier score: "
                f"seven classes {show('brier_seven_class')}, melanoma {show('brier_melanoma')}. Melanoma AUROC "
                f"{show('auroc_melanoma')}. The top-class ECE says nothing about the melanoma probability the rules read.", ""]
    d = b["benign_urgent_rules_minus_matched_threshold"]
    out += ["| Triage method (gate applied to all) | Melanoma images urgent | Benign images urgent |", "|---|---|---|"]
    for key, name in (("rules", "Rules"), ("argmax", "Top class (argmax)"),
                      ("threshold_matched", "P(mel) threshold, matched to the rules' melanoma recall"),
                      ("threshold_from_validation", "P(mel) threshold, fixed from validation")):
        cells = [f"{100 * k / n:.1f}% ({k}/{n})" for k, n in (b[key]["melanoma_urgent"], b[key]["benign_urgent"])]
        out.append(f"| {name} | {cells[0]} | {cells[1]} |")
    shown = "established" if d["ci_high"] < 0 else "NOT established"
    out += ["", f"Benign urgent, rules minus matched threshold: {100 * d['diff']:+.1f} points (95% CI {100 * d['ci_low']:+.1f} to "
            f"{100 * d['ci_high']:+.1f}). Fewer benign urgent than the threshold is **{shown}**.", ""]
    for attr, r in res.get("o5_subgroups", {}).items():
        if r["exploratory"]:
            continue
        for name, g in r["gaps"].items():
            text = "; ".join(f"{x['difference']} {x['points']:+.1f} points (95% CI {x['ci95'][0]:+.1f} to {x['ci95'][1]:+.1f}): "
                             f"{x['reading']}" for x in g["pairs"]) or g["reading"]
            out.append(f"- {name.replace('_', ' ').capitalize()} by {attr.replace('_', ' ')}: {text}.")
    return out + [""]


def report(res: dict, meta: dict) -> str:
    o2r = res["o2"]
    lines = [f"# DERM-32 scoring: {meta['split']} split", "",
             f"{res['images']:,} images, {res['lesions']:,} lesions. Predictions: `{meta['predictions']}` "
             f"(SHA-256 {meta['predictions_sha256'][:12]}). Rules: {meta.get('rules_version') or 'C2 from the run'}. "
             f"Melanoma operating point P(mel) >= {meta['mel_threshold']}.", "",
             f"**O2 primary definition: {meta['o2_primary']} ({meta['o2_status']}).** "
             + ("It is a proposal, not an approved requirement change; the other two counts are supplementary."
                if meta["o2_status"] != "APPROVED" else "Approved."), "",
             "| O2 criterion | Image level | Lesion level, any image | Lesion level, all images | Target |",
             "|---|---|---|---|---|"]
    for name in ("melanoma_urgent", "malignant_referred"):
        r = o2r[name]
        lines.append(f"| {name.replace('_', ' ')} | {pct(r['image'])} | {pct(r['lesion_any_image'])} | "
                     f"{pct(r['lesion_all_images'])} | {100 * r['target']:.0f}% |")
    for name in ("benign_urgent", "benign_referred"):
        r = o2r[name]
        lines.append(f"| {name.replace('_', ' ')} | {pct(r['image'])} | {pct(r['lesion_any_image'])} | "
                     f"{pct(r['lesion_all_images'])} | lower is better |")
    lines += ["", "Benign rows: the headline is **image level** (or lesion level, any image). Counting a benign lesion only "
              "when all its images are urgent would understate false alarms, so that column is never the benign headline."]
    o1r, cov, cal = res["o1"], res["coverage"], res["o5_calibration"]
    bs = o1r["lesion_bootstrap"]
    lines += ["", f"**O1.** Balanced accuracy {o1r['balanced_accuracy']:.4f} (lesion bootstrap 95% CI "
              f"{bs['balanced_accuracy_ci95'][0]:.4f}-{bs['balanced_accuracy_ci95'][1]:.4f}); melanoma recall "
              f"{pct(o1r['mel_recall'])}. Every image counts; refused or failed images are never correct.",
              "", f"**Coverage.** {cov['by_status']}; refusal rate {pct(cov['refusal_rate'])}"
              + (" — ABOVE the 5% limit." if cov["refusals_above_limit"] else "."),
              "", f"**O5.** Top-label ECE (15 bins, assessed images): {cal['ece_top_label_15_bins']}.", "",
              *more_lines(res), "No target is declared met from this file alone: read each figure with its CI and the protocol."]
    return "\n".join(lines) + "\n"


def finished_run(predictions: Path) -> dict:
    """The record evaluation.predict leaves when it reaches the last image; refuses anything else."""
    record = predictions.parent / "test_predict_run.json"
    if predictions.resolve() != (TEST_RUN / "test_outcomes.csv").resolve() or not record.is_file():
        raise ScoringError("the test split is scored only from the finished output of evaluation.predict")
    run = json.loads(record.read_text(encoding="utf-8"))
    if not run.get("finished") or run["images"] != run["expected_images"]:
        raise ScoringError("the prediction stage did not finish")
    if run["outcomes_sha256"] != sha256_file(predictions):
        raise ScoringError(f"{predictions.name} changed after the prediction stage")
    if run["manifest_sha256"] != sha256_file(MANIFEST):
        raise ScoringError("the freeze manifest changed after the prediction stage")
    return run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mel-threshold", type=float, required=True, help="frozen O1 operating point from validation")
    ap.add_argument("--rules", type=Path, default=None, help="rule file, only if the CSV has no urgency column")
    ap.add_argument("--definition", type=Path, default=O2_DEFINITION)
    ap.add_argument("--spec", type=Path, default=None, help="test split: the frozen spec, for the manifest check")
    ap.add_argument("--metadata", type=Path, default=None, help="test split: the metadata CSV, for the manifest check")
    ap.add_argument("--confirm", default=None, help="test split only: the confirmation phrase")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    test = a.split == "test"
    if test:
        if a.out.resolve() != TEST_RUN.resolve():
            raise SystemExit(f"test results go to {TEST_RUN} only")
        check_test_authorised(a.confirm)  # the seal comes first
        if a.n_boot != N_BOOT:
            raise SystemExit(f"the test split uses {N_BOOT} resamples (protocol section 2)")
        if a.spec is None or a.metadata is None:
            raise SystemExit("the test split needs --spec and --metadata, to check them against the manifest")
        if (a.out / "score.STARTED").exists():
            claim_run(a.out, "score")  # raises: already scored
        verify(MANIFEST, spec=a.spec, rules=a.rules or ACTIVE_RULES, definition=a.definition, metadata=a.metadata,
               mel_threshold=a.mel_threshold)
        finished_run(a.predictions)
        df = load_outcomes(a.predictions, "test", confirm=a.confirm)
    else:
        if a.out.resolve() == TEST_RUN.resolve():
            raise SystemExit("validation results must not be written to the test-run folder")
        df = load_outcomes(a.predictions, "val", rules=a.rules)
    definition = json.loads(a.definition.read_text(encoding="utf-8"))
    res = score(df, definition, a.mel_threshold, a.n_boot)
    gone = missing_measures(res)
    if test and gone:
        raise ScoringError(f"promised measures are missing, nothing was written: {gone}")
    meta = {"split": a.split, "predictions": (a.predictions.relative_to(ROOT) if a.predictions.is_relative_to(ROOT)
                                              else a.predictions).as_posix(),
            "predictions_sha256": sha256_file(a.predictions), "mel_threshold": a.mel_threshold,
            "rules_version": df.attrs.get("rules_version"), "o2_primary": definition["primary"],
            "o2_status": definition["status"], "o2_definition_sha256": sha256_file(a.definition),
            "missing_measures": gone}
    if test:
        claim_run(a.out, "score")  # everything is computed and complete: only now is the stage used
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "metrics.json").write_text(json.dumps({"meta": meta} | res, indent=2, default=_jsonable), encoding="utf-8")
    f = flags(df, definition)
    keep = ["image_id", "lesion_id", "dx", "status", "urgency"]
    df[keep].assign(urgent=f["urgent"], referred=f["referred"]).to_csv(a.out / "outcomes_scored.csv", index=False)
    (a.out / "README.md").write_text(report(res, meta), encoding="utf-8")
    print(report(res, meta))
    bad = sum(res["coverage"]["by_status"][s] for s in ("technical_failure", "invalid_input", "missing"))
    if bad:
        print(f"NOT CLEAN: {bad} images failed or are missing. They count as failures in every figure above.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
