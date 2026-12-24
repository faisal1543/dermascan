"""DERM-15 / DERM-30: the fuzzy layer against simpler triage methods, on validation only.

Reads one validation C1 CSV (default: the DERM-14 ResNet-18 baseline), runs the triage methods on
the same CNN outputs, and saves the comparison that objective O2 asks for:

- fuzzy:      the rule base in reasoning/rules/ (urgent / routine / monitor), with age and body site
- argmax:     urgent if the top class is malignant (mel, bcc, akiec), otherwise monitor
- threshold:  urgent if P(melanoma) >= t, otherwise monitor. t is set on validation to give the same
              melanoma recall as the method it is compared with ("at equal melanoma recall", O2)
- plain rules: the same rules, sources, inputs, age and body site as the fuzzy layer, but each term is
              simply true or false (true from half membership up) and the strongest true rule decides.
              It is derived from the rule file, never tuned, and shows what the fuzzy grading adds (N9)

Statistics for "at equal melanoma recall" (corrected 24 Dec 2026, audit finding N5). The threshold is not a
fixed number: it is matched to the fuzzy layer's melanoma recall on the data at hand. `rematched_bootstrap`
therefore resamples whole lesions of every class, recomputes the fuzzy layer's melanoma recall in each
resample, matches the threshold to it again, and only then compares the benign urgent rates. The earlier
interval kept one threshold fixed and resampled benign lesions only, which hid most of the uncertainty.

Usage:
    python -m reasoning.compare_baselines --rules reasoning/rules/rules_v1.json \\
        --out results/derm15_fuzzy_v1                                     # DERM-15, historical
    python -m reasoning.compare_baselines --out results/derm30_baselines \\
        --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv  # active rules

Every row must be a validation image (Ground rule 2): rows of the other splits are dropped as the split file is read, and no
test image or prediction is used. Nothing is tuned here.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.guard import split_rows
from perception.metrics import wilson_interval
from reasoning.fuzzy import CATEGORY_ORDER, CLASSES, MALIGNANT, TriageEngine, clean_age, read_c1

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = ROOT / "results" / "derm14_resnet18_baseline" / "val_predictions.csv"
DEFAULT_SPLITS = ROOT / "splits" / "splits.csv"
REFERRED = ("urgent", "routine")


# --- data ---------------------------------------------------------------------------------

def load_validation(predictions: Path, splits: Path = DEFAULT_SPLITS) -> pd.DataFrame:
    """Validation C1 rows joined with lesion_id. Refuses anything that is not exactly the val split."""
    df = pd.read_csv(predictions)
    val = pd.DataFrame(split_rows("val", splits))[["image_id", "lesion_id"]]  # other splits are never kept in memory
    df = df.drop(columns=[c for c in ("lesion_id", "split") if c in df.columns])
    df = df.merge(val, on="image_id", how="left", validate="one_to_one")
    outside = int(df["lesion_id"].isna().sum())
    if outside:
        raise ValueError(f"{outside} rows are not validation images: this comparison uses validation only (Ground rule 2)")
    if len(df) != len(val):
        raise ValueError(f"expected all {len(val)} validation images, got {len(df)}")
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

def plain_rules_urgency(engine: TriageEngine, rec: dict, age=None, site=None) -> str:
    """The engine's own rule base with the grading taken out: a term is true from half membership up.

    Score rules: the most urgent category of any true rule (no true rule: routine, the engine's own fallback R0).
    Floor rules: raise the category when true. The gate is the same as the engine's."""
    crisp = read_c1(rec)
    if not crisp["assessable"]:
        return "cannot_assess"
    crisp["age"], crisp["site"] = clean_age(age), engine.clean_site(site)
    degrees = engine.fuzzify(crisp)
    holds = lambda rule: all(degrees[var][term] >= 0.5 for var, term in rule["if"])
    level = [CATEGORY_ORDER.index(r["then"]) for r in engine.rules if r["kind"] == "score" and holds(r)]
    urgency = max(level) if level else CATEGORY_ORDER.index("routine")
    floors = [CATEGORY_ORDER.index(r["at_least"]) for r in engine.rules if r["kind"] == "floor" and holds(r)]
    return CATEGORY_ORDER[max([urgency, *floors])]


def plain_rules_triage(df: pd.DataFrame, engine: TriageEngine) -> pd.Series:
    return pd.Series([plain_rules_urgency(engine, r, r.get("age"), r.get("localization"))
                      for r in df.to_dict("records")], index=df.index)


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
            "n_lesions": int(len(per)), "n_boot": n_boot, "method": "paired lesion bootstrap, both methods fixed"}


def rematched_bootstrap(urgent: pd.Series, p_mel: pd.Series, is_mel: pd.Series, benign: pd.Series,
                        groups: pd.Series, n_boot: int = 2000, seed: int = 42, eligible: pd.Series | None = None) -> dict:
    """Benign urgent rate, method minus P(melanoma) threshold at equal melanoma recall, with an honest 95% CI.

    Every resample draws whole lesions of all classes, recounts the method's urgent melanomas, takes the largest
    threshold that sends at least that many (resampled) melanomas urgent, and compares the benign urgent rates.
    `eligible` marks images the threshold may send urgent (False for images the out-of-scope gate refused: they
    are never urgent for either method). Benign rates keep every benign image in the denominator."""
    u, p = urgent.to_numpy(bool), p_mel.to_numpy(float)
    m, b = is_mel.to_numpy(bool), benign.to_numpy(bool)
    ok = np.ones(len(u), bool) if eligible is None else eligible.to_numpy(bool)
    p = np.where(ok, p, -np.inf)
    codes, uniq = pd.factorize(groups)
    order = np.argsort(-p[m], kind="stable")
    mel_idx, mel_p = np.flatnonzero(m)[order], p[m][order]

    def diff(w: np.ndarray) -> float:
        need = w[m & u].sum()
        if need <= 0:
            t = np.inf
        else:
            t = mel_p[np.searchsorted(np.cumsum(w[mel_idx]), need)]
        n = w[b].sum()
        return float((w[b & u].sum() - w[b & (p >= t) & ok].sum()) / n) if n else math.nan

    rng = np.random.default_rng(seed)
    point = diff(np.ones(len(u)))
    draws = np.array([diff(np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes])
                      for _ in range(n_boot)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi), "n_lesions": int(len(uniq)), "n_boot": n_boot,
            "method": "lesion bootstrap, threshold matched again in every resample"}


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
    methods = {f"fuzzy ({engine.version})": fz["urgency"], "argmax": am, "plain rules": plain_rules_triage(df, engine)}
    methods.update({name: threshold_triage(df["p_mel_"], t) for name, t in cutoffs.items()})
    summary = {name: summarise(u, df) for name, u in methods.items()}
    benign = ~df["is_malignant"]
    matched = methods["threshold @ fuzzy melanoma recall"]
    paired = {
        "fuzzy - threshold (benign urgent, equal melanoma recall)":
            rematched_bootstrap(fz["urgency"] == "urgent", df["p_mel_"], df["is_mel"], benign, df["lesion_id"]),
        "fuzzy - argmax (benign urgent, NOT at equal melanoma recall)":
            paired_bootstrap(fz["urgency"] == "urgent", am == "urgent", benign, df["lesion_id"]),
        "fuzzy - plain rules (benign urgent, NOT at equal melanoma recall)":
            paired_bootstrap(fz["urgency"] == "urgent", methods["plain rules"] == "urgent", benign, df["lesion_id"]),
        "fuzzy - plain rules (melanomas urgent)":
            paired_bootstrap(fz["urgency"] == "urgent", methods["plain rules"] == "urgent", df["is_mel"], df["lesion_id"]),
    }
    return {"df": df, "fuzzy": fz, "methods": methods, "summary": summary, "cutoffs": cutoffs,
            "paired": paired, "rules_version": engine.version, "lesions": lesion_counts(methods, df),
            "agreement": agreement(fz["urgency"], methods["plain rules"], df)}


def lesion_counts(methods: dict, df: pd.DataFrame) -> dict:
    """O2 as approved (18 Dec): a lesion counts only if every one of its images does."""
    out = {}
    for name, u in methods.items():
        for key, hit, mask in (("melanoma_urgent", u == "urgent", df["is_mel"]),
                               ("malignant_referred", u.isin(REFERRED), df["is_malignant"])):
            by = hit[mask].groupby(df["lesion_id"][mask]).all()
            out.setdefault(name, {})[key] = [int(by.sum()), int(len(by))]
    return out


def agreement(a: pd.Series, b: pd.Series, df: pd.DataFrame) -> dict:
    """Where the fuzzy grading changes the recommendation compared with the plain rules."""
    differs, rank = a != b, {c: i for i, c in enumerate(CATEGORY_ORDER)}
    raised = a.map(rank) > b.map(rank)
    urgent_differs = (a == "urgent") != (b == "urgent")
    count = lambda flag: {"melanoma": int((flag & df["is_mel"]).sum()),
                          "other_malignant": int((flag & df["is_malignant"] & ~df["is_mel"]).sum()),
                          "benign": int((flag & ~df["is_malignant"]).sum()), "all": int(flag.sum())}
    return {"images": int(len(df)), "same": int((~differs).sum()), "same_urgent_or_not": int((~urgent_differs).sum()),
            "fuzzy_more_urgent": count(differs & raised), "fuzzy_less_urgent": count(differs & ~raised)}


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
        f"# {res['rules_version']} against simpler triage methods (validation)",
        "",
        f"Generated by `python -m reasoning.compare_baselines` from `{predictions.relative_to(ROOT) if predictions.is_relative_to(ROOT) else predictions}`",
        f"({df['model_version'].iloc[0]}). Rules `{res['rules_version']}`.",
        f"Validation only, without the out-of-scope gate: {len(df):,} images, {df['lesion_id'].nunique():,} lesions,",
        f"{int(df['is_mel'].sum())} melanomas, {int(df['is_malignant'].sum())} malignant, {int((~df['is_malignant']).sum()):,} benign. No test image or prediction was used.",
        "",
        "Each cell: rate (k/n; 95% Wilson CI), counted per image. Argmax and the thresholds have two levels only",
        "(urgent or monitor). Plain rules use the same rules and inputs as the fuzzy layer, without the grading.",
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
        "The approved O2 count is per lesion: every image of the lesion must qualify.",
        "",
        "| Method | Melanoma lesions urgent (target 85%) | Malignant lesions referred (target 95%) |",
        "|---|---|---|",
    ]
    for name, c in res["lesions"].items():
        (a, n), (r, m) = c["melanoma_urgent"], c["malignant_referred"]
        lines.append(f"| {name} | {100 * a / n:.1f}% ({a}/{n}) | {100 * r / m:.1f}% ({r}/{m}) |")
    lines += ["", f"Image level, fuzzy layer: melanomas urgent {100 * fz_s['melanoma_urgent']['rate']:.1f}%, malignant "
              f"referred {100 * fz_s['malignant_referred']['rate']:.1f}%.", "", "## Paired comparisons", ""]
    for name, p in res["paired"].items():
        verdict = "lower" if p["ci_high"] < 0 else "higher" if p["ci_low"] > 0 else "difference not established"
        lines.append(f"- {name}: {100 * p['diff']:+.1f} points (95% CI {100 * p['ci_low']:+.1f} to "
                     f"{100 * p['ci_high']:+.1f}; {p['method']}; {p['n_lesions']:,} lesions): **{verdict}**")
    ag = res["agreement"]
    more, less = ag["fuzzy_more_urgent"], ag["fuzzy_less_urgent"]
    lines += [
        "",
        "## What the fuzzy grading changes, against the plain rules",
        "",
        f"The recommendation is the same for {ag['same']:,} of {ag['images']:,} images "
        f"({100 * ag['same'] / ag['images']:.1f}%), and the urgent-or-not answer for {ag['same_urgent_or_not']:,} "
        f"({100 * ag['same_urgent_or_not'] / ag['images']:.1f}%).",
        "",
        "| Fuzzy layer compared with plain rules | Melanoma | Other malignant | Benign |",
        "|---|---|---|---|",
        f"| More urgent | {more['melanoma']} | {more['other_malignant']} | {more['benign']} |",
        f"| Less urgent | {less['melanoma']} | {less['other_malignant']} | {less['benign']} |",
    ]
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
        "\"unknown\" term, which fires no context rule. The result is the one the image evidence alone gives. It can be",
        "less urgent than the result with the age or site filled in (floors F3 and F4 need them).",
        "",
    ]
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "paired.json").write_text(json.dumps({"paired": res["paired"], "lesions": res["lesions"],
                                                 "agreement": ag, "rules_version": res["rules_version"]}, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The fuzzy layer against simpler triage methods, on validation")
    ap.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--rules", type=Path, default=None, help="rule file (default: the active rules)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    res = run(args.predictions.resolve(), args.splits, TriageEngine(args.rules) if args.rules else None)
    write_outputs(res, args.out, args.predictions.resolve())
    print((args.out / "comparison.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
