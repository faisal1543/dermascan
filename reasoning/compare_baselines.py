"""DERM-15: the fuzzy layer v1 against the argmax and threshold baselines, on validation only.

Reads one validation C1 CSV (default: the DERM-14 ResNet-18 baseline), runs three triage methods on
the same CNN outputs, and saves the comparison that objective O2 asks for:

- fuzzy:      the rule base in reasoning/rules/ (urgent / routine / monitor), with age and body site
- argmax:     urgent if the top class is malignant (mel, bcc, akiec), otherwise monitor
- threshold:  urgent if P(melanoma) >= t, otherwise monitor. t is set on validation to give the same
              melanoma recall as the method it is compared with ("at equal melanoma recall", O2)

Usage:
    python -m reasoning.compare_baselines
    python -m reasoning.compare_baselines --predictions <val C1 csv> --out results/derm15_fuzzy_v1

The test split is never read: every row must be a validation image (Ground rule 2). Breakpoints are
not tuned here; that is DERM-27, also on validation only.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from perception.metrics import wilson_interval
from reasoning.fuzzy import CLASSES, MALIGNANT, TriageEngine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = ROOT / "results" / "derm14_resnet18_baseline" / "val_predictions.csv"
DEFAULT_SPLITS = ROOT / "splits" / "splits.csv"
DEFAULT_OUT = ROOT / "results" / "derm15_fuzzy_v1"
REFERRED = ("urgent", "routine")


# --- data ---------------------------------------------------------------------------------

def load_validation(predictions: Path, splits: Path = DEFAULT_SPLITS) -> pd.DataFrame:
    """Validation C1 rows joined with lesion_id. Refuses anything that is not exactly the val split."""
    df = pd.read_csv(predictions)
    split = pd.read_csv(splits)[["image_id", "lesion_id", "split"]]
    df = df.drop(columns=[c for c in ("lesion_id", "split") if c in df.columns])
    df = df.merge(split, on="image_id", how="left", validate="one_to_one")
    if df["split"].isna().any():
        raise ValueError(f"{int(df['split'].isna().sum())} rows are not in splits.csv")
    wrong = df.loc[df["split"] != "val", "split"].unique().tolist()
    if wrong:
        raise ValueError(f"rows from {wrong} found: this comparison uses validation only (Ground rule 2)")
    n_val = int((pd.read_csv(splits)["split"] == "val").sum())
    if len(df) != n_val:
        raise ValueError(f"expected all {n_val} validation images, got {len(df)}")
    prob_cols = [f"p_{c}" for c in CLASSES] if "p_mel" in df.columns else [f"prob_{c}" for c in CLASSES]
    df["p_mel_"] = df[prob_cols[CLASSES.index("mel")]]
    df["top_class"] = np.array(CLASSES)[df[prob_cols].to_numpy().argmax(axis=1)]
    df["is_mel"] = df["dx"] == "mel"
    df["is_malignant"] = df["dx"].isin(MALIGNANT)
    return df.reset_index(drop=True)


# --- the three methods ----------------------------------------------------------------------

def fuzzy_triage(df: pd.DataFrame, engine: TriageEngine) -> pd.DataFrame:
    rows = []
    for rec in df.to_dict("records"):
        age = rec.get("age")
        site = rec.get("localization")
        c2 = engine.assess(rec, age=age, site=site)
        applied = [f["id"] for f in c2["fired_rules"] if f.get("applied", True)]
        rows.append({"urgency": c2["urgency"], "score": c2["score"],
                     "uncertainty_term": c2["inputs"]["uncertainty_term"],
                     "rules": ";".join(applied)})
    return pd.DataFrame(rows, index=df.index)


def argmax_triage(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.where(df["top_class"].isin(MALIGNANT), "urgent", "monitor"), index=df.index)


def threshold_triage(p_mel: pd.Series, t: float) -> pd.Series:
    return pd.Series(np.where(p_mel >= t, "urgent", "monitor"), index=p_mel.index)


def matched_threshold(p_mel, is_mel, n_urgent_melanomas: int) -> float:
    """Largest cut-off on P(melanoma) that sends at least n_urgent_melanomas melanomas urgent."""
    mel_probs = np.sort(np.asarray(p_mel)[np.asarray(is_mel)])[::-1]
    if not 0 < n_urgent_melanomas <= len(mel_probs):
        raise ValueError(f"need 1..{len(mel_probs)} melanomas, got {n_urgent_melanomas}")
    return float(mel_probs[n_urgent_melanomas - 1])


# --- measures -------------------------------------------------------------------------------

def rate(flags: pd.Series, mask: pd.Series) -> dict:
    k, n = int(flags[mask].sum()), int(mask.sum())
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n if n else math.nan, "ci_low": lo, "ci_high": hi}


def summarise(urgency: pd.Series, df: pd.DataFrame) -> dict:
    """O2 measures for one method."""
    urgent = urgency == "urgent"
    referred = urgency.isin(REFERRED)
    benign = ~df["is_malignant"]
    return {
        "melanoma_urgent": rate(urgent, df["is_mel"]),
        "malignant_referred": rate(referred, df["is_malignant"]),
        "malignant_urgent": rate(urgent, df["is_malignant"]),
        "benign_urgent": rate(urgent, benign),
        "benign_referred": rate(referred, benign),
        "counts": dict(Counter(urgency)),
    }


def paired_bootstrap(a: pd.Series, b: pd.Series, mask: pd.Series, groups: pd.Series,
                     n_boot: int = 2000, seed: int = 42) -> dict:
    """Difference in rate (a - b) among mask rows, 95% CI from resampling whole lesions."""
    sub = pd.DataFrame({"a": a[mask].astype(float), "b": b[mask].astype(float), "g": groups[mask]})
    per = sub.groupby("g").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    A, B, N = per["a"].to_numpy(), per["b"].to_numpy(), per["n"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    diffs = (A[idx].sum(1) - B[idx].sum(1)) / N[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float((A.sum() - B.sum()) / N.sum()), "ci_low": float(lo), "ci_high": float(hi),
            "n_lesions": int(len(per)), "n_boot": n_boot}


# --- report ---------------------------------------------------------------------------------

def pct(r: dict) -> str:
    return f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']}; {100 * r['ci_low']:.1f}–{100 * r['ci_high']:.1f})"


def run(predictions: Path = DEFAULT_PREDICTIONS, splits: Path = DEFAULT_SPLITS,
        engine: TriageEngine | None = None) -> dict:
    engine = engine or TriageEngine()
    df = load_validation(predictions, splits)
    fz = fuzzy_triage(df, engine)
    am = argmax_triage(df)
    fz_mel = int(((fz["urgency"] == "urgent") & df["is_mel"]).sum())
    am_mel = int(((am == "urgent") & df["is_mel"]).sum())
    o2_mel = math.ceil(0.85 * int(df["is_mel"].sum()))
    cutoffs = {
        "threshold @ fuzzy melanoma recall": matched_threshold(df["p_mel_"], df["is_mel"], fz_mel),
        "threshold @ argmax melanoma recall": matched_threshold(df["p_mel_"], df["is_mel"], am_mel),
        "threshold @ 85% melanoma recall": matched_threshold(df["p_mel_"], df["is_mel"], o2_mel),
    }
    methods = {f"fuzzy ({engine.version})": fz["urgency"], "argmax": am}
    methods.update({name: threshold_triage(df["p_mel_"], t) for name, t in cutoffs.items()})
    summary = {name: summarise(u, df) for name, u in methods.items()}
    benign = ~df["is_malignant"]
    matched = methods["threshold @ fuzzy melanoma recall"]
    paired = {
        "fuzzy - threshold (benign urgent, equal melanoma recall)":
            paired_bootstrap(fz["urgency"] == "urgent", matched == "urgent", benign, df["lesion_id"]),
        "fuzzy - argmax (benign urgent)":
            paired_bootstrap(fz["urgency"] == "urgent", am == "urgent", benign, df["lesion_id"]),
    }
    return {"df": df, "fuzzy": fz, "methods": methods, "summary": summary, "cutoffs": cutoffs,
            "paired": paired, "rules_version": engine.version}


def write_outputs(res: dict, out: Path, predictions: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df, fz, summary = res["df"], res["fuzzy"], res["summary"]

    rows = []
    for name, s in summary.items():
        row = {"method": name, "cutoff_p_mel": res["cutoffs"].get(name)}
        for key in ("melanoma_urgent", "malignant_referred", "malignant_urgent", "benign_urgent", "benign_referred"):
            row.update({f"{key}_k": s[key]["k"], f"{key}_n": s[key]["n"], f"{key}_rate": round(s[key]["rate"], 4),
                        f"{key}_ci_low": round(s[key]["ci_low"], 4), f"{key}_ci_high": round(s[key]["ci_high"], 4)})
        for u in ("urgent", "routine", "monitor"):
            row[f"n_{u}"] = s["counts"].get(u, 0)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)

    misses = df[df["is_mel"] & (fz["urgency"] != "urgent")].copy()
    misses = misses.assign(fuzzy_urgency=fz["urgency"], fuzzy_score=fz["score"], fuzzy_rules=fz["rules"],
                           uncertainty_term=fz["uncertainty_term"])
    cols = ["image_id", "lesion_id", "p_mel_", "p_malignant", "entropy", "uncertainty_term", "age",
            "localization", "top_class", "fuzzy_urgency", "fuzzy_score", "fuzzy_rules"]
    misses[cols].rename(columns={"p_mel_": "p_mel"}).sort_values("p_mel", ascending=False).round(4).to_csv(
        out / "melanomas_not_urgent.csv", index=False)

    fz_name = next(iter(summary))
    benign_urgent = fz[(~df["is_malignant"]) & (fz["urgency"] == "urgent")]
    drivers = Counter(r for rules in benign_urgent["rules"] for r in rules.split(";")
                      if r.startswith(("R1", "F2", "F3", "F4")))
    missing_age, unknown_site = int(df["age"].isna().sum()), int((df["localization"].fillna("unknown") == "unknown").sum())

    lines = [
        "# DERM-15: fuzzy layer v1 vs argmax and threshold baselines (validation)",
        "",
        f"Generated by `python -m reasoning.compare_baselines` from `{predictions.relative_to(ROOT) if predictions.is_relative_to(ROOT) else predictions}`",
        f"({df['model_version'].iloc[0]}, raw softmax). Rules `{res['rules_version']}` with placeholder breakpoints",
        f"(not tuned yet; DERM-27). Validation only: {len(df):,} images, {df['lesion_id'].nunique():,} lesions,",
        f"{int(df['is_mel'].sum())} melanomas, {int(df['is_malignant'].sum())} malignant, {int((~df['is_malignant']).sum()):,} benign. The test split was not read.",
        "",
        "Each cell: rate (k/n; 95% Wilson CI). Baselines have two levels only (urgent or monitor).",
        "",
        "| Method | P(mel) cut-off | Melanomas urgent | Malignant urgent or routine | Benign urgent | Benign referred |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        cut = res["cutoffs"].get(name)
        lines.append(f"| {name} | {'' if cut is None else f'{cut:.4f}'} | {pct(s['melanoma_urgent'])} | "
                     f"{pct(s['malignant_referred'])} | {pct(s['benign_urgent'])} | {pct(s['benign_referred'])} |")
    fz_s = summary[fz_name]
    lines += [
        "",
        "## O2 check on validation",
        "",
        f"- Melanomas urgent ≥ 85%: **{100 * fz_s['melanoma_urgent']['rate']:.1f}%** "
        f"({'met' if fz_s['melanoma_urgent']['rate'] >= 0.85 else 'not met'})",
        f"- Malignant lesions urgent or routine ≥ 95%: **{100 * fz_s['malignant_referred']['rate']:.1f}%** "
        f"({'met' if fz_s['malignant_referred']['rate'] >= 0.95 else 'not met'})",
    ]
    for name, p in res["paired"].items():
        verdict = "lower" if p["ci_high"] < 0 else "higher" if p["ci_low"] > 0 else "no clear difference"
        lines.append(f"- Benign urgent, {name.split('(')[0].strip()}: {100 * p['diff']:+.1f} points "
                     f"(95% CI {100 * p['ci_low']:+.1f} to {100 * p['ci_high']:+.1f}; paired bootstrap over "
                     f"{p['n_lesions']:,} benign lesions): **{verdict}**")
    lines += [
        "",
        "## Where the fuzzy layer's benign urgent cases come from",
        "",
        f"{len(benign_urgent)} benign images were sent urgent. Rules pointing to urgent among them "
        "(score rule R1 counted when it fired at any strength, floor rules F2–F4 when applied): "
        + ", ".join(f"{r} {n}" for r, n in sorted(drivers.items())) + ".",
        "",
        "## Melanomas not sent urgent",
        "",
        f"{len(misses)} of {int(df['is_mel'].sum())} melanomas (listed in `melanomas_not_urgent.csv`): "
        + ", ".join(f"{u} {n}" for u, n in Counter(misses['fuzzy_urgency']).most_common()) + ".",
        "",
        "## Missing metadata",
        "",
        f"{missing_age} images have no age and {unknown_site} have body site unknown. Both map to the neutral",
        "\"unknown\" term, which fires no context rule and so cannot lower urgency (tested in `tests/test_reasoning.py`).",
        "",
    ]
    (out / "comparison.md").write_text("\n".join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DERM-15: fuzzy v1 vs baselines on validation")
    ap.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    res = run(args.predictions.resolve(), args.splits)
    write_outputs(res, args.out, args.predictions.resolve())
    print((args.out / "comparison.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
