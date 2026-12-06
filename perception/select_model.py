"""DERM-26: choose the perception model on VALIDATION with a rule fixed before looking at results.

Numpy only, so CI tests it. Input: one .npz per trained model from perception/evaluate_runs.py, each
holding validation logits for three test-time-augmentation modes (none, flip4, dihedral8), the labels,
lesion ids and a CPU latency estimate.

Pre-registered rule (written 6 Dec 2026, before the DERM-26 runs finished):
 1. Candidates: every model x TTA mode; plus two equal-weight ensembles with dihedral8 TTA:
    "all" (every model) and "top3" (the three best single models by step-4 BA, dihedral8).
 2. Calibration: each model gets its own temperature (validation NLL); an ensemble averages the
    calibrated probabilities and then gets one more temperature, so its C1 probabilities are calibrated.
 3. Operating point: melanoma is predicted when P(mel) >= t, otherwise the argmax of the other classes.
    t is the LARGEST threshold giving validation melanoma recall >= 0.80. The margin above the O1 target
    (0.75) allows for the drop expected on the sealed test set (the 95% CI half-width at n = 166 is ~0.06).
 4. Primary metric: balanced accuracy at that operating point.
 5. Winner: highest BA. A candidate within 0.01 BA of the best (inside validation noise) that is faster on
    CPU is preferred (O6: under 3 s per case). Ties beyond that go to the simpler candidate (fewer models).
 6. Uncertainty: paired, lesion-grouped bootstrap (2,000 resamples of lesion_id) of the BA difference
    between the winner and the ResNet-18 baseline without TTA. A CI that includes 0 means "not shown better".

Caveat recorded in the output: t is tuned on the same validation set it is scored on, so validation
melanoma recall is >= 0.80 by construction. Only the sealed test run (DERM-32) gives an unbiased number.

    python -m perception.select_model --inputs runs/eval/*.npz --out results/derm26_selection
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from perception.calibration import expected_calibration_error, fit_temperature, softmax
from perception.labels import CLASS_TO_INDEX, CLASSES
from perception.metrics import balanced_accuracy, per_class_report

MEL = CLASS_TO_INDEX["mel"]
TTA_MODES = ("none", "flip4", "dihedral8")
MIN_MEL_RECALL = 0.80
NEAR_TIE = 0.01


# ---------------------------------------------------------------- operating point
def predict_with_threshold(probs: np.ndarray, t: float) -> np.ndarray:
    """Melanoma if P(mel) >= t, otherwise the most likely non-melanoma class."""
    probs = np.asarray(probs, dtype=float)
    others = probs.copy()
    others[:, MEL] = -1.0
    pred = others.argmax(axis=1)
    pred[probs[:, MEL] >= t] = MEL
    return pred


def tuned_mel_threshold(probs: np.ndarray, labels, min_recall: float = MIN_MEL_RECALL) -> float:
    """Largest threshold whose melanoma recall is >= min_recall (fewest false melanoma calls)."""
    labels = np.asarray(labels, dtype=int)
    p_mel = np.asarray(probs)[:, MEL]
    mel_scores = np.sort(p_mel[labels == MEL])[::-1]
    if len(mel_scores) == 0:
        raise ValueError("no melanoma cases to tune the threshold on")
    k = int(np.ceil(min_recall * len(mel_scores)))  # melanomas that must be caught
    return float(mel_scores[k - 1])


# ---------------------------------------------------------------- statistics
def grouped_bootstrap_diff(labels, pred_a, pred_b, groups, n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap over groups (lesions) of BA(a) - BA(b). Returns the point estimate and 95% CI."""
    labels, pred_a, pred_b = (np.asarray(x) for x in (labels, pred_a, pred_b))
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        diffs[b] = balanced_accuracy(labels[idx], pred_a[idx]) - balanced_accuracy(labels[idx], pred_b[idx])
    point = balanced_accuracy(labels, pred_a) - balanced_accuracy(labels, pred_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot,
            "groups": int(len(uniq))}


# ---------------------------------------------------------------- candidates
def score(probs: np.ndarray, labels) -> dict:
    t = tuned_mel_threshold(probs, labels)
    pred = predict_with_threshold(probs, t)
    report = per_class_report(labels, pred)
    mel = next(r for r in report if r["class"] == "mel")
    argmax_pred = np.asarray(probs).argmax(axis=1)
    return {"threshold": round(t, 4), "balanced_accuracy": balanced_accuracy(labels, pred),
            "mel_recall": mel["recall"], "mel_precision": mel["precision"],
            "argmax_balanced_accuracy": balanced_accuracy(labels, argmax_pred),
            "ece": expected_calibration_error(probs, labels), "per_class": report, "_pred": pred}


def load_runs(paths) -> dict:
    runs = {}
    for p in paths:
        z = np.load(p, allow_pickle=False)
        runs[Path(p).stem] = {k: z[k] for k in z.files}
    names = list(runs)
    ref = runs[names[0]]
    for n in names[1:]:
        if not np.array_equal(runs[n]["image_id"], ref["image_id"]):
            raise ValueError(f"{n} has a different image order from {names[0]}")
    return runs


def calibrated(logits: np.ndarray, labels) -> tuple[np.ndarray, float]:
    t = fit_temperature(logits, labels)
    return softmax(logits, t), t


def ensemble_probs(prob_list, labels) -> tuple[np.ndarray, float]:
    """Mean of calibrated probabilities, then one more temperature on its log so C1 stays calibrated."""
    mean = np.mean(prob_list, axis=0)
    log_mean = np.log(np.clip(mean, 1e-12, 1.0))
    t = fit_temperature(log_mean, labels)
    return softmax(log_mean, t), t


def select(runs: dict, baseline: str, n_boot: int = 2000) -> dict:
    any_run = next(iter(runs.values()))
    labels, groups = any_run["label"].astype(int), any_run["lesion_id"]
    cands, cal = {}, {}
    for name, r in runs.items():
        for mode in TTA_MODES:
            probs, t = calibrated(r[f"logits_{mode}"], labels)
            cal[(name, mode)] = probs
            s = score(probs, labels)
            factor = {"none": 1, "flip4": 4, "dihedral8": 8}[mode]
            cands[f"{name}|{mode}"] = s | {"members": [name], "tta": mode, "temperature": round(t, 4),
                                           "cpu_seconds": float(r["cpu_forward_s"]) * factor
                                           + float(r["cpu_overhead_s"])}
    singles = sorted(runs, key=lambda n: cands[f"{n}|dihedral8"]["balanced_accuracy"], reverse=True)
    for ens_name, members in (("ensemble-all", list(runs)), ("ensemble-top3", singles[:3])):
        if len(members) < 2:
            continue
        probs, t = ensemble_probs([cal[(m, "dihedral8")] for m in members], labels)
        s = score(probs, labels)
        cands[f"{ens_name}|dihedral8"] = s | {
            "members": members, "tta": "dihedral8", "temperature": round(t, 4),
            "cpu_seconds": sum(float(runs[m]["cpu_forward_s"]) * 8 for m in members)
            + max(float(runs[m]["cpu_overhead_s"]) for m in members)}

    best_ba = max(c["balanced_accuracy"] for c in cands.values())
    near = [k for k, c in cands.items() if c["balanced_accuracy"] >= best_ba - NEAR_TIE]
    within_budget = [k for k in near if cands[k]["cpu_seconds"] < 3.0] or near
    winner = min(within_budget, key=lambda k: (cands[k]["cpu_seconds"], len(cands[k]["members"]),
                                               -cands[k]["balanced_accuracy"]))
    best = max(cands, key=lambda k: cands[k]["balanced_accuracy"])

    base_key = f"{baseline}|none"
    boot = {}
    for key in dict.fromkeys([winner, best]):
        boot[key] = grouped_bootstrap_diff(labels, cands[key]["_pred"], cands[base_key]["_pred"], groups, n_boot)
    return {"candidates": cands, "winner": winner, "highest_ba": best, "baseline": base_key, "bootstrap": boot,
            "rule": {"min_mel_recall": MIN_MEL_RECALL, "near_tie": NEAR_TIE, "cpu_budget_s": 3.0}}


# ---------------------------------------------------------------- report
def write_report(result: dict, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    cands = result["candidates"]
    rows = sorted(cands.items(), key=lambda kv: kv[1]["balanced_accuracy"], reverse=True)
    lines = ["# DERM-26 model selection (validation, n = %d)" % sum(r["n"] for r in rows[0][1]["per_class"]), "",
             f"Rule: melanoma threshold = largest with validation recall >= {MIN_MEL_RECALL:.2f}; pick on balanced "
             f"accuracy at that threshold; within {NEAR_TIE} BA prefer the faster candidate (CPU < 3 s).", "",
             "| Candidate | TTA | BA at threshold | Mel recall | Mel precision | Argmax BA | ECE | T | CPU s (est.) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, c in rows:
        name = key.split("|")[0]
        mark = " **(winner)**" if key == result["winner"] else ""
        lines.append(f"| {name}{mark} | {c['tta']} | {c['balanced_accuracy']:.3f} | {c['mel_recall']:.3f} | "
                     f"{c['mel_precision']:.3f} | {c['argmax_balanced_accuracy']:.3f} | {c['ece']:.3f} | "
                     f"{c['temperature']:.2f} | {c['cpu_seconds']:.2f} |")
    w = cands[result["winner"]]
    lines += ["", f"**Winner:** `{result['winner']}` (members: {', '.join(w['members'])}; threshold {w['threshold']}).",
              f"Highest BA overall: `{result['highest_ba']}`.", "",
              "Paired lesion-grouped bootstrap vs the ResNet-18 baseline (no TTA, same threshold rule):", ""]
    for key, b in result["bootstrap"].items():
        verdict = "better" if b["ci_low"] > 0 else ("worse" if b["ci_high"] < 0 else "not shown different")
        lines.append(f"- `{key}`: BA difference {b['diff']:+.3f} (95% CI {b['ci_low']:+.3f} to {b['ci_high']:+.3f}, "
                     f"{b['groups']} lesions, {b['n_boot']} resamples): {verdict}")
    lines += ["", "Per-class recall of the winner:", "", "| Class | n | Recall [95% CI] | Precision |", "|---|---|---|---|"]
    for r in w["per_class"]:
        lines.append(f"| {r['class']} | {r['n']} | {r['recall']:.3f} [{r['recall_ci_low']:.2f}-{r['recall_ci_high']:.2f}] | "
                     f"{r['precision']:.3f} |")
    lines += ["", "Caveat: the threshold is tuned and scored on the same validation set, so validation melanoma "
              "recall is >= 0.80 by construction. CPU seconds are estimated on Kaggle's CPU (forward passes x TTA "
              "+ Grad-CAM overhead); the O6 number is measured on the demo laptop. The test set was not read."]
    text = "\n".join(lines) + "\n"
    (out / "README.md").write_text(text)
    clean = {k: {kk: vv for kk, vv in v.items() if kk != "_pred"} for k, v in cands.items()}
    (out / "selection.json").write_text(json.dumps(result | {"candidates": clean}, indent=2, default=float))
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description="DERM-26 model selection on validation")
    ap.add_argument("--inputs", nargs="+", required=True, help=".npz files from perception.evaluate_runs")
    ap.add_argument("--baseline", default="resnet18-baseline")
    ap.add_argument("--out", type=Path, default=Path("results/derm26_selection"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    result = select(load_runs(args.inputs), args.baseline, args.n_boot)
    print(write_report(result, args.out))


if __name__ == "__main__":
    main()
