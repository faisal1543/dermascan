"""DERM-53: temperature scaling and calibration error on validation (objective O5: ECE <= 0.10).

DERM-26 already fits the temperatures as part of model selection (perception/select_model.py). This script
reports calibration for the candidates that can be served and writes the calibrated validation C1 CSV that
the fuzzy layer is tuned on (DERM-27). It uses the same functions as select_model, so the served maths
(perception/ensemble.py) and these numbers agree:

    member m:  p_m = softmax( log(mean over 8 dihedral views of softmax) / T_m )
    ensemble:  p   = softmax( log(mean over members of p_m) / T_ens )

For each candidate it reports top-label ECE (15 equal-width bins):
  - before: no temperature at all (every T = 1)
  - after:  with the fitted temperatures (what the app serves)
  - after, cross-fitted: temperatures fitted on half of the lesions and scored on the other half, both ways.
    Fitting and scoring on the same images flatters the "after" number; this one does not.
  - 95% CI for the "after" ECE from a lesion-grouped bootstrap (temperatures held fixed).

Usage (on the eval files from perception.evaluate_runs; validation only, Ground rule 2):
    python -m perception.calibration_report --inputs runs/eval/*.npz \
        --metadata results/derm14_resnet18_baseline/val_predictions.csv --out results/derm53_calibration
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perception.calibration import expected_calibration_error, fit_temperature, softmax
from perception.labels import CLASSES
from perception.select_model import load_runs

MALIGNANT = ("mel", "bcc", "akiec")
# name -> (members, TTA). The single models are the candidates that meet O6 on the demo laptop (DERM-28).
CANDIDATES = {
    "ensemble-all": (["convnext-small-288", "convnext-tiny", "convnext-tiny-384", "effnet-b0",
                      "effnet-b3-300", "resnet18-384", "resnet18-baseline"], "dihedral8"),
    "ensemble-top3": (["resnet18-384", "convnext-tiny-384", "resnet18-baseline"], "dihedral8"),
    "convnext-small-288-none": (["convnext-small-288"], "none"),
    "resnet18-baseline-none": (["resnet18-baseline"], "none"),
}
N_BINS = 15
MIN_BIN_N = 10  # bins with fewer images are drawn hollow and unconnected in the plot (too noisy to read)


# ------------------------------------------------------------------ maths (numpy only, tested in CI)
def log_probs(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(p, dtype=float), 1e-12, 1.0))


def ensemble(member_logits: list[np.ndarray], member_t: list[float], ens_t: float) -> np.ndarray:
    """The served ensemble for given temperatures. member_logits are log mean-softmax over TTA views."""
    mean = np.mean([softmax(lg, t) for lg, t in zip(member_logits, member_t)], axis=0)
    return softmax(log_probs(mean), ens_t)


def fit_ensemble(member_logits: list[np.ndarray], labels: np.ndarray) -> tuple[list[float], float]:
    """Member temperatures, then the ensemble temperature, all by validation NLL (as in select_model).
    A single model has no ensemble step, so its ensemble temperature is 1."""
    member_t = [fit_temperature(lg, labels) for lg in member_logits]
    if len(member_logits) == 1:
        return member_t, 1.0
    mean = np.mean([softmax(lg, t) for lg, t in zip(member_logits, member_t)], axis=0)
    return member_t, fit_temperature(log_probs(mean), labels)


def lesion_halves(lesion_ids: np.ndarray, seed: int = 42) -> np.ndarray:
    """Boolean mask: True for images whose lesion falls in half A (all images of a lesion stay together)."""
    lesions = np.unique(lesion_ids)
    rng = np.random.default_rng(seed)
    half_a = set(rng.permutation(lesions)[: len(lesions) // 2])
    return np.array([lid in half_a for lid in lesion_ids])


def cross_fitted_probs(member_logits, labels, lesion_ids, seed: int = 42) -> np.ndarray:
    """Each half is calibrated with temperatures fitted on the other half only."""
    a = lesion_halves(lesion_ids, seed)
    out = np.empty((len(labels), len(CLASSES)))
    for fit_mask in (a, ~a):
        mt, et = fit_ensemble([lg[fit_mask] for lg in member_logits], labels[fit_mask])
        out[~fit_mask] = ensemble([lg[~fit_mask] for lg in member_logits], mt, et)
    return out


def ece_bootstrap_ci(probs, labels, lesion_ids, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% CI of ECE by resampling whole lesions (temperatures held fixed)."""
    lesions, inverse = np.unique(lesion_ids, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(lesions))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(lesions), len(lesions))
        idx = np.concatenate([rows_of[i] for i in pick])
        stats.append(expected_calibration_error(probs[idx], labels[idx], N_BINS))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def reliability_bins(probs, labels, n_bins: int = N_BINS) -> list[dict]:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                         "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return rows


def c1_frame(probs: np.ndarray, image_ids, model_version: str) -> pd.DataFrame:
    """Offline C1 columns (docs/contracts.md v1.1): p_<class>, p_malignant, normalised entropy."""
    df = pd.DataFrame(probs, columns=[f"p_{c}" for c in CLASSES])
    df.insert(0, "image_id", list(image_ids))
    df["p_malignant"] = df[[f"p_{c}" for c in MALIGNANT]].sum(axis=1)
    q = np.clip(probs, 1e-12, 1.0)
    df["entropy"] = -(q * np.log(q)).sum(axis=1) / np.log(len(CLASSES))
    df["model_version"] = model_version
    return df


# ------------------------------------------------------------------ report
def analyse(runs: dict, candidates: dict = CANDIDATES) -> dict:
    ref = next(iter(runs.values()))
    labels, lesion_ids, image_ids = ref["label"].astype(int), ref["lesion_id"], ref["image_id"]
    out = {"n_images": int(len(labels)), "n_lesions": int(len(np.unique(lesion_ids))),
           "n_bins": N_BINS, "candidates": {}}
    for name, (members, tta) in candidates.items():
        logits = [runs[m][f"logits_{tta}"] for m in members]
        mt, et = fit_ensemble(logits, labels)
        before = ensemble(logits, [1.0] * len(logits), 1.0)
        after = ensemble(logits, mt, et)
        crossed = cross_fitted_probs(logits, labels, lesion_ids)
        lo, hi = ece_bootstrap_ci(after, labels, lesion_ids)
        members_info = []
        for m, lg, t in zip(members, logits, mt):
            members_info.append({"name": m, "temperature": round(t, 4),
                                 "ece_before": expected_calibration_error(softmax(lg, 1.0), labels, N_BINS),
                                 "ece_after": expected_calibration_error(softmax(lg, t), labels, N_BINS)})
        out["candidates"][name] = {
            "members": members_info, "tta": tta, "ensemble_temperature": round(et, 4),
            "ece_before": expected_calibration_error(before, labels, N_BINS),
            "ece_after": expected_calibration_error(after, labels, N_BINS),
            "ece_after_ci": [lo, hi],
            "ece_after_crossfit": expected_calibration_error(crossed, labels, N_BINS),
            "argmax_unchanged": bool((after.argmax(1) == ensemble(logits, mt, 1.0).argmax(1)).all()),
            "reliability_before": reliability_bins(before, labels),
            "reliability_after": reliability_bins(after, labels),
            "_probs": after, "_image_ids": image_ids,
        }
    return out


def plot(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(result["candidates"])
    cols = min(len(names), 2)
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        c = result["candidates"][name]
        ax.plot([0, 1], [0, 1], color="#9ca3af", lw=1, ls="--", label="perfect calibration")
        for key, colour, label in (("reliability_before", "#d97706", f"before (ECE {c['ece_before']:.3f})"),
                                   ("reliability_after", "#2563eb", f"after T (ECE {c['ece_after']:.3f})")):
            big = [b for b in c[key] if b["n"] >= MIN_BIN_N]
            small = [b for b in c[key] if b["n"] < MIN_BIN_N]
            ax.plot([b["confidence"] for b in big], [b["accuracy"] for b in big], marker="o", ms=4,
                    color=colour, lw=1.6, label=label)
            ax.scatter([b["confidence"] for b in small], [b["accuracy"] for b in small], s=18,
                       facecolors="none", edgecolors=colour, lw=1)
        t = (f"ensemble T {c['ensemble_temperature']:.2f}" if len(c["members"]) > 1
             else f"T {c['members'][0]['temperature']:.2f}")
        ax.set_title(f"{name} ({c['tta']}; {t})", fontsize=11)
        ax.set_xlabel("Confidence (top class)")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(f"Reliability on validation ({result['n_images']:,} images, {N_BINS} bins; "
                 f"hollow points: bins with fewer than {MIN_BIN_N} images)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write(result: dict, metadata: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(metadata)[["image_id", "dx", "age", "sex", "localization"]]
    for name, c in result["candidates"].items():
        df = c1_frame(c["_probs"], c["_image_ids"], f"cnn-{name}-v1")
        df = meta.merge(df, on="image_id", how="right", validate="one_to_one")
        if df["dx"].isna().any():
            raise ValueError("metadata is missing for some validation images")
        df.round(6).to_csv(out / f"val_predictions_{name}.csv", index=False)
    plot(result, out / "reliability.png")
    clean = {k: v for k, v in result.items() if k != "candidates"}
    clean["candidates"] = {n: {k: v for k, v in c.items() if not k.startswith("_")}
                           for n, c in result["candidates"].items()}
    (out / "calibration.json").write_text(json.dumps(clean, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DERM-53 calibration report (validation only)")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--metadata", type=Path, required=True, help="any validation C1 CSV with dx/age/sex/site")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    result = analyse(load_runs(args.inputs))
    write(result, args.metadata, args.out)
    for name, c in result["candidates"].items():
        print(f"{name}: ECE {c['ece_before']:.3f} -> {c['ece_after']:.3f} "
              f"(95% CI {c['ece_after_ci'][0]:.3f}-{c['ece_after_ci'][1]:.3f}; cross-fitted {c['ece_after_crossfit']:.3f}); "
              f"T_ens {c['ensemble_temperature']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
