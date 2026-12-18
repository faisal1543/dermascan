"""DERM-27 follow-up audit (proposal only): infeasible folds, repeated-split uncertainty, a fair A-vs-B comparison,
and a separate look at the malignant-referral shortfall. Validation only; the active rule file is never changed.

    python -m reasoning.derm27_audit --predictions results/derm53_calibration/val_predictions_resnet18-baseline-none.csv \
        --out results/derm27_proposal/audit

Design (fixed before running):
- Splits: 50 repeats of StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=repeat), stratified by diagnosis,
  grouped by lesion_id; one set of splits shared by every procedure.
- Melanoma procedures choose the melanoma-term shift on the TRAINING half only: A needs training-half melanoma-urgent
  >= 85%, B >= 89% (development target); both also need training-half malignant referred >= 95% ("strict"). The
  smallest move from the current rules that qualifies is chosen; if none qualifies the fold is INFEASIBLE.
- Pre-declared fallback (sensitivity analysis only): because the melanoma shift barely changes malignant referral
  (checked per fold below), the shift is chosen on the melanoma criterion alone ("decoupled"); if no shift reaches the
  melanoma target on the training half, the shift with the highest training-half melanoma-urgent rate is taken (ties:
  the smaller move). Malignant referral is still reported against 95% on every held-out half.
- O2 counts are image-level, as in DERM-15. Lesion-level malignant referral is reported alongside, not substituted.
- Uncertainty: (1) spread of held-out halves (empirical percentiles: NOT a CI); (2) partition-level values (each
  repeat pools its two halves, which together cover every validation image once); (3) Nadeau-Bengio corrected
  standard error for repeated train/test splits; (4) a lesion bootstrap of the whole nested procedure.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from perception.metrics import wilson_interval
from reasoning.compare_baselines import fuzzy_triage, load_validation
from reasoning.fuzzy import RULES_V1, TriageEngine

MEL_SHIFTS = (0.05, 0.025, 0.0, -0.025, -0.05, -0.075, -0.10, -0.125, -0.15)
MAL_SHIFTS = (0.0, -0.025, -0.05, -0.075, -0.10, -0.125, -0.15, -0.175, -0.20)
PROCEDURES = {"A": 0.85, "B": 0.89}
MAL_TARGET = 0.95
REPEATS, SEED = 50, 42
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


# ------------------------------------------------------------------ urgencies for every shift (rules act per image)
def shift_input(base: dict, name: str, shift: float) -> dict:
    spec = copy.deepcopy(base)
    for term in spec["inputs"][name]["terms"].values():
        term["params"] = [p if p in (0, 1) else round(min(1.0, max(0.0, p + shift)), 4) for p in term["params"]]
    spec["version"] = f"{base['version']}+{name}{shift:+.3f}"
    return spec


def urgency_table(df: pd.DataFrame, name: str, shifts) -> dict[float, np.ndarray]:
    base = json.loads(RULES_V1.read_text())
    out = {}
    with tempfile.TemporaryDirectory() as d:
        for s in shifts:
            p = Path(d) / "r.json"
            p.write_text(json.dumps(shift_input(base, name, s)))
            out[s] = fuzzy_triage(df, TriageEngine(p))["urgency"].to_numpy()
    return out


class Arrays:
    """Per-image boolean matrices (images x shifts) so that every fold is a cheap index operation."""

    def __init__(self, df, urg: dict[float, np.ndarray], shifts):
        self.shifts = list(shifts)
        self.is_mel = df["is_mel"].to_numpy()
        self.is_mal = df["is_malignant"].to_numpy()
        self.urgent = np.column_stack([urg[s] == "urgent" for s in self.shifts])
        self.referred = np.column_stack([np.isin(urg[s], ["urgent", "routine"]) for s in self.shifts])

    def rates(self, idx):
        mel, mal, ben = self.is_mel[idx], self.is_mal[idx], ~self.is_mal[idx]
        u, r = self.urgent[idx], self.referred[idx]
        return {"mel_urgent": (u[mel].sum(0), mel.sum()), "mal_referred": (r[mal].sum(0), mal.sum()),
                "ben_urgent": (u[ben].sum(0), ben.sum()), "ben_referred": (r[ben].sum(0), ben.sum())}


def choose(train_rates, shifts, target_key, target, other=None):
    """Smallest move qualifying on the training half; (shift index or None, reason)."""
    k, n = train_rates[target_key]
    rate = k / n
    ok = rate >= target - 1e-12
    if other:
        ok_other = train_rates[other[0]][0] / train_rates[other[0]][1] >= other[1] - 1e-12
        both = ok & ok_other
    else:
        ok_other, both = np.ones_like(ok), ok
    order = sorted(range(len(shifts)), key=lambda i: abs(shifts[i]))  # smallest move first
    for i in order:
        if both[i]:
            return i, "feasible"
    reasons = []
    if not ok.any():
        reasons.append(f"{target_key} target unreachable (max {rate.max():.4f} < {target})")
    elif other and not ok_other.any():
        reasons.append(f"{other[0]} below {other[1]} at every shift (max {(train_rates[other[0]][0] / train_rates[other[0]][1]).max():.4f})")
    else:
        reasons.append("no single shift meets both targets")
    return None, "; ".join(reasons)


def fallback_choice(train_rates, shifts, target_key, target):
    k, n = train_rates[target_key]
    rate = k / n
    order = sorted(range(len(shifts)), key=lambda i: abs(shifts[i]))
    for i in order:
        if rate[i] >= target - 1e-12:
            return i, "decoupled: target met on training half"
    best = max(order, key=lambda i: (rate[i], -abs(shifts[i])))
    return best, "fallback: target unreachable, highest training-half rate taken"


# ------------------------------------------------------------------ splits and folds
def make_splits(df, repeats=REPEATS):
    out = []
    for rep in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(sgkf.split(df, df["dx"], groups=df["lesion_id"])):
            out.append((rep, fold, tr, te))
    return out


def held_out_row(arr: Arrays, te, i) -> dict:
    r = arr.rates(te)
    row = {}
    for key, (k, n) in r.items():
        row[f"{key}_k"], row[f"{key}_n"] = int(k[i]), int(n)
        row[f"{key}_rate"] = round(float(k[i] / n), 4) if n else None
    return row


def run_melanoma_folds(df, arr: Arrays, splits) -> pd.DataFrame:
    rows = []
    les = df["lesion_id"].to_numpy()
    i0 = arr.shifts.index(0.0)
    hard_mal = arr.is_mal & ~arr.referred[:, i0]  # malignant images the current rules leave at monitor
    for rep, fold, tr, te in splits:
        trr = arr.rates(tr)
        common = {"repeat": rep, "fold": fold,
                  "train_mel_images": int(arr.is_mel[tr].sum()), "train_mel_lesions": int(pd.unique(les[tr][arr.is_mel[tr]]).size),
                  "heldout_mel_images": int(arr.is_mel[te].sum()), "heldout_mel_lesions": int(pd.unique(les[te][arr.is_mel[te]]).size),
                  "train_mal_images": int(arr.is_mal[tr].sum()), "heldout_mal_images": int(arr.is_mal[te].sum()),
                  "train_unreferred_malignant_images": int(hard_mal[tr].sum()),
                  "train_max_mel_urgent": round(float((trr["mel_urgent"][0] / trr["mel_urgent"][1]).max()), 4),
                  "train_mal_referred_min": round(float((trr["mal_referred"][0] / trr["mal_referred"][1]).min()), 4),
                  "train_mal_referred_max": round(float((trr["mal_referred"][0] / trr["mal_referred"][1]).max()), 4)}
        for proc, target in PROCEDURES.items():
            i, reason = choose(trr, arr.shifts, "mel_urgent", target, ("mal_referred", MAL_TARGET))
            row = {**common, "procedure": proc, "policy": "strict", "feasible": i is not None, "reason": reason,
                   "shift_chosen": arr.shifts[i] if i is not None else None}
            if i is not None:
                row |= held_out_row(arr, te, i)
            rows.append(row)
            j, why = fallback_choice(trr, arr.shifts, "mel_urgent", target)
            rows.append({**common, "procedure": proc, "policy": "decoupled+fallback", "feasible": True, "reason": why,
                         "shift_chosen": arr.shifts[j], **held_out_row(arr, te, j)})
        for s in (-0.05, -0.075):
            i = arr.shifts.index(s)
            rows.append({**common, "procedure": f"fixed {s:+.3f}", "policy": "fixed (chosen on full validation)",
                         "feasible": True, "reason": "fixed", "shift_chosen": s, **held_out_row(arr, te, i)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summaries and uncertainty
def pct(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return None
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
            "p2.5": round(float(np.percentile(v, 2.5)), 4), "median": round(float(np.median(v)), 4),
            "p97.5": round(float(np.percentile(v, 97.5)), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}


def nadeau_bengio(values, n_train, n_test):
    """Corrected resampled t interval (Nadeau and Bengio, 2003): var = (1/J + n_test/n_train) * s^2."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    j = len(v)
    if j < 2:
        return None
    from scipy import stats
    se = math.sqrt((1 / j + n_test / n_train) * v.var(ddof=1))
    t = stats.t.ppf(0.975, j - 1)
    return {"mean": round(float(v.mean()), 4), "corrected_se": round(se, 4),
            "ci95": [round(float(v.mean() - t * se), 4), round(float(v.mean() + t * se), 4)], "J": j}


def partition_level(fr: pd.DataFrame, key: str) -> dict:
    """Pool the two halves of each repeat (together they cover every image once). A repeat with an infeasible half is
    reported as infeasible, not pooled."""
    vals, infeasible = [], 0
    for rep, g in fr.groupby("repeat"):
        if len(g) != 2 or not g["feasible"].all():
            infeasible += 1
            continue
        vals.append((g[f"{key}_k"].sum()) / (g[f"{key}_n"].sum()))
    return {"partitions_pooled": len(vals), "partitions_with_an_infeasible_half": infeasible, "distribution": pct(vals)}


def summarise(df_folds: pd.DataFrame, n_img: int) -> dict:
    out = {}
    for (proc, policy), g in df_folds.groupby(["procedure", "policy"], sort=False):
        feas = g[g["feasible"]]
        mel = feas["mel_urgent_rate"]
        entry = {"halves": int(len(g)), "feasible": int(g["feasible"].sum()), "infeasible": int((~g["feasible"]).sum()),
                 "shift_chosen_counts": {("infeasible" if pd.isna(k) else f"{k:+.3f}"): int(v)
                                         for k, v in g["shift_chosen"].value_counts(dropna=False).items()}}
        entry["eligible_only"] = {k: pct(feas[f"{k}_rate"]) for k in ("mel_urgent", "mal_referred", "ben_urgent", "ben_referred")}
        entry["all_halves_outcome"] = {
            "infeasible": int((~g["feasible"]).sum()),
            "feasible_heldout_mel_urgent_below_85": int((mel < 0.85).sum()),
            "feasible_heldout_mel_urgent_at_least_85": int((mel >= 0.85).sum()),
            "feasible_heldout_mal_referred_below_95": int((feas["mal_referred_rate"] < 0.95).sum()),
            "feasible_heldout_both_targets_met": int(((mel >= 0.85) & (feas["mal_referred_rate"] >= 0.95)).sum())}
        entry["partition_level_mel_urgent"] = partition_level(g, "mel_urgent")
        entry["partition_level_mal_referred"] = partition_level(g, "mal_referred")
        entry["nadeau_bengio_mel_urgent"] = nadeau_bengio(mel, n_img / 2, n_img / 2)
        entry["nadeau_bengio_ben_urgent"] = nadeau_bengio(feas["ben_urgent_rate"], n_img / 2, n_img / 2)
        out[f"{proc} | {policy}"] = entry
    return out


def lesion_bootstrap(df, arr: Arrays, n_boot=300, repeats=5, seed=SEED) -> dict:
    """Bootstrap the whole nested procedure: resample lesions with replacement (all copies of a lesion share one group), rebuild the
    split-half folds, re-run selection on training halves, and average the held-out results."""
    rng = np.random.default_rng(seed)
    les = df["lesion_id"].to_numpy()
    uniq, inv = np.unique(les, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    dx = df["dx"].to_numpy()
    res = {f"{p}|{pol}": {"mean_mel": [], "mean_ben": [], "infeasible_share": []}
           for p in PROCEDURES for pol in ("strict", "decoupled+fallback")}
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        # copies of one lesion share its group, so a lesion never sits in both halves of a fold
        grp = np.concatenate([np.full(len(members[g]), g) for g in pick])
        folds = []
        for rep in range(repeats):
            sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=1000 * b + rep)
            folds += [(idx[tr], idx[te]) for tr, te in sgkf.split(idx, dx[idx], groups=grp)]
        for p, target in PROCEDURES.items():
            for pol in ("strict", "decoupled+fallback"):
                mels, bens, inf = [], [], 0
                for tr, te in folds:
                    trr = arr.rates(tr)
                    if pol == "strict":
                        i, _ = choose(trr, arr.shifts, "mel_urgent", target, ("mal_referred", MAL_TARGET))
                    else:
                        i, _ = fallback_choice(trr, arr.shifts, "mel_urgent", target)
                    if i is None:
                        inf += 1
                        continue
                    ter = arr.rates(te)
                    mels.append(ter["mel_urgent"][0][i] / ter["mel_urgent"][1])
                    bens.append(ter["ben_urgent"][0][i] / ter["ben_urgent"][1])
                r = res[f"{p}|{pol}"]
                r["mean_mel"].append(np.mean(mels) if mels else np.nan)
                r["mean_ben"].append(np.mean(bens) if bens else np.nan)
                r["infeasible_share"].append(inf / len(folds))
    out = {}
    for k, r in res.items():
        out[k] = {key: {"mean": round(float(np.nanmean(v)), 4), "sd": round(float(np.nanstd(v, ddof=1)), 4),
                        "ci95_percentile": [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]}
                  for key, v in r.items()}
        out[k]["bootstrap_resamples"] = n_boot
        out[k]["repeats_per_resample"] = repeats
    return out


def cluster_bootstrap_rate(hit: np.ndarray, groups: np.ndarray, n_boot: int = 4000, seed: int = SEED) -> dict:
    """Rate of a FIXED rule with a lesion-cluster bootstrap CI (resample lesions; each lesion keeps its images).
    This is the sampling uncertainty of one fixed rule on this data, not of a selection procedure."""
    g = pd.DataFrame({"g": groups, "h": hit.astype(int)}).groupby("g")["h"].agg(["sum", "count"])
    k, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([k[i].sum() / n[i].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(n_boot))])
    rate = k.sum() / n.sum()
    se_bin = math.sqrt(rate * (1 - rate) / n.sum())
    lo, hi = wilson_interval(int(k.sum()), int(n.sum()))
    return {"k": int(k.sum()), "n_images": int(n.sum()), "n_lesions": int(len(g)), "rate": round(float(rate), 4),
            "lesion_bootstrap_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "lesion_bootstrap_se": round(float(boots.std()), 4), "wilson_ci95_images_independent": [round(lo, 4), round(hi, 4)],
            "design_effect": round(float((boots.std() / se_bin) ** 2), 2) if se_bin else None, "n_boot": n_boot}


def within_repeat_correlation(folds: pd.DataFrame) -> dict:
    """Correlation of melanoma-urgent between the two complementary halves of a repeat. Nadeau-Bengio assumes every
    pair of held-out estimates correlates at about n_test/n_total (+0.5 for halves)."""
    out = {"assumed_by_nadeau_bengio": 0.5}
    for (p, pol), g in folds.groupby(["procedure", "policy"]):
        w = g[g["feasible"]].pivot(index="repeat", columns="fold", values="mel_urgent_rate").dropna()
        out[f"{p}|{pol}"] = {"repeats": int(len(w)),
                             "within_repeat_corr": round(float(np.corrcoef(w[0], w[1])[0, 1]), 3) if len(w) > 2 else None}
    return out


def selection_optimism(arr: Arrays, splits) -> dict:
    """How far the held-out melanoma-urgent rate falls below the training-half rate at the shift the training half
    chose: an estimate of the optimism of choosing a shift and scoring it on the same data."""
    out = {}
    r = lambda R, k: R["mel_urgent"][0][k] / R["mel_urgent"][1]
    for p, target in PROCEDURES.items():
        for pol in ("strict", "decoupled+fallback"):
            tr_at, te_at = [], []
            for _, _, tr, te in splits:
                trr = arr.rates(tr)
                if pol == "strict":
                    i, _ = choose(trr, arr.shifts, "mel_urgent", target, ("mal_referred", MAL_TARGET))
                else:
                    i, _ = fallback_choice(trr, arr.shifts, "mel_urgent", target)
                if i is None:
                    continue
                tr_at.append(r(trr, i))
                te_at.append(r(arr.rates(te), i))
            out[f"{p}|{pol}"] = {"halves": len(te_at), "train_rate_at_chosen_shift": round(float(np.mean(tr_at)), 4),
                                 "heldout_rate": round(float(np.mean(te_at)), 4),
                                 "optimism": round(float(np.mean(tr_at) - np.mean(te_at)), 4)}
    return out


def melanoma_lesion_definitions(df, arr) -> dict:
    """Melanoma-urgent under the three counting rules (image, lesion any image, lesion all images) for fixed shifts,
    so the O2 melanoma and malignant criteria can be read on the same definition."""
    les = df["lesion_id"].to_numpy()[arr.is_mel]
    out = {}
    for sh in (0.0, -0.05, -0.075):
        hit = arr.urgent[arr.is_mel, arr.shifts.index(sh)]
        g = pd.DataFrame({"l": les, "h": hit}).groupby("l")["h"]
        n = int(g.ngroups)
        k_any, k_all = int(g.any().sum()), int(g.all().sum())
        out[f"{sh:+.3f}"] = {
            "image_level": {"k": int(hit.sum()), "n": int(len(hit)), "rate": round(float(hit.mean()), 4)},
            "lesion_any_image": {"k": k_any, "n": n, "rate": round(k_any / n, 4),
                                 "wilson95": [round(x, 4) for x in wilson_interval(k_any, n)]},
            "lesion_all_images": {"k": k_all, "n": n, "rate": round(k_all / n, 4),
                                  "wilson95": [round(x, 4) for x in wilson_interval(k_all, n)]},
            "lesion_weighted_share": round(float(g.mean().mean()), 4)}
    return out


def overlap_stats(df, splits) -> dict:
    les = df["lesion_id"].to_numpy()
    held = [frozenset(les[te]) for _, _, _, te in splits]
    jac = []
    for a in range(len(held)):
        for b in range(a + 1, len(held)):
            if splits[a][0] != splits[b][0]:
                jac.append(len(held[a] & held[b]) / len(held[a] | held[b]))
    per_lesion = pd.Series([l for h in held for l in h]).value_counts()
    return {"unique_lesions": int(len(set(les))), "unique_images": int(len(les)), "held_out_halves": len(held),
            "halves_per_repeat_are_disjoint_and_cover_all": all(
                (held[2 * r] & held[2 * r + 1]) == frozenset() and len(held[2 * r] | held[2 * r + 1]) == len(set(les))
                for r in range(len(held) // 2)),
            "times_each_lesion_is_held_out": {"min": int(per_lesion.min()), "max": int(per_lesion.max())},
            "jaccard_overlap_between_held_out_halves_of_different_repeats": pct(jac)}


# ------------------------------------------------------------------ malignant referral
def malignant_cases(df, urg0: np.ndarray, fz: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(urgency=urg0, rules=fz["rules"].to_numpy(), score=fz["score"].to_numpy(),
                  uncertainty_term=fz["uncertainty_term"].to_numpy())
    miss = d[d["is_malignant"] & ~np.isin(d["urgency"], ["urgent", "routine"])].copy()
    lesion_alias = {l: f"L{i + 1:02d}" for i, l in enumerate(sorted(miss["lesion_id"].unique()))}
    mal_all = d[d["is_malignant"]]
    referred_by_lesion = np.isin(mal_all["urgency"], ["urgent", "routine"])
    any_ref = pd.Series(referred_by_lesion, index=mal_all.index).groupby(mal_all["lesion_id"]).any()
    miss = miss.sort_values(["p_malignant"]).reset_index(drop=True)
    probs = miss[[f"p_{c}" for c in CLASSES]].to_numpy()
    out = pd.DataFrame({
        "case": [f"M{i + 1:02d}" for i in range(len(miss))],
        "lesion": miss["lesion_id"].map(lesion_alias),
        "true_class": miss["dx"], "cnn_top_class": [CLASSES[i] for i in probs.argmax(1)],
        "p_mel": miss["p_mel"].round(4), "p_bcc": miss["p_bcc"].round(4), "p_akiec": miss["p_akiec"].round(4),
        "p_malignant": miss["p_malignant"].round(4), "entropy": miss["entropy"].round(4),
        "uncertainty_term": miss["uncertainty_term"], "age_band": pd.cut(miss["age"], [-1, 29, 59, 200], labels=["<30", "30-59", "60+"]).astype(str),
        "urgency": miss["urgency"], "score": miss["score"].round(1), "rules_fired": miss["rules"],
        "another_image_of_lesion_referred": miss["lesion_id"].map(any_ref)})
    out["reason"] = np.where(out["p_malignant"] < 0.2,
                             "CNN sees a benign lesion: P(malignant) < 0.2 and P(mel) < 0.15, only 'malignancy low -> monitor' fires",
                             "weak evidence: medium-melanoma and medium-malignancy rules fire weakly; defuzzified score stays in the monitor band")
    return out


def run_malignancy_folds(df, arr: Arrays, splits) -> pd.DataFrame:
    rows = []
    for rep, fold, tr, te in splits:
        trr = arr.rates(tr)
        i, reason = choose(trr, arr.shifts, "mal_referred", MAL_TARGET)
        row = {"repeat": rep, "fold": fold, "procedure": "malignancy shift (target 95% on training half)", "feasible": i is not None,
               "reason": reason, "shift_chosen": arr.shifts[i] if i is not None else None,
               "train_max_mal_referred": round(float((trr["mal_referred"][0] / trr["mal_referred"][1]).max()), 4)}
        if i is not None:
            row |= held_out_row(arr, te, i)
        rows.append(row)
        rows.append({"repeat": rep, "fold": fold, "procedure": "current rules (no shift)", "feasible": True, "reason": "current",
                     "shift_chosen": 0.0, "train_max_mal_referred": None, **held_out_row(arr, te, arr.shifts.index(0.0))})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    df = load_validation(a.predictions)
    n = len(df)
    mel_arr = Arrays(df, urgency_table(df, "melanoma", MEL_SHIFTS), MEL_SHIFTS)
    mal_urg = urgency_table(df, "malignancy", MAL_SHIFTS)
    mal_arr = Arrays(df, mal_urg, MAL_SHIFTS)
    splits = make_splits(df)

    # fairness: one split list, one urgency table, one denominator rule for every procedure
    mel_folds = run_melanoma_folds(df, mel_arr, splits)
    mel_folds.to_csv(a.out / "melanoma_shift_folds.csv", index=False)
    infeasible = mel_folds[(mel_folds["policy"] == "strict") & ~mel_folds["feasible"]]
    infeasible.to_csv(a.out / "infeasible_folds.csv", index=False)
    strict = mel_folds[mel_folds["policy"] == "strict"]
    inf_a = set(map(tuple, strict[(strict.procedure == "A") & ~strict.feasible][["repeat", "fold"]].to_numpy()))
    inf_b = set(map(tuple, strict[(strict.procedure == "B") & ~strict.feasible][["repeat", "fold"]].to_numpy()))
    both = strict.pivot_table(index=["repeat", "fold"], columns="procedure", values="mel_urgent_rate")
    paired = both.dropna()
    mal_change = (mel_arr.referred[mel_arr.is_mal].sum(0) / mel_arr.is_mal.sum())

    fz0 = fuzzy_triage(df, TriageEngine())
    cases = malignant_cases(df, mel_arr_urg0 := np.array(urgency_table(df, "melanoma", (0.0,))[0.0]), fz0)
    cases.to_csv(a.out / "malignant_not_referred.csv", index=False)
    mal_folds = run_malignancy_folds(df, mal_arr, splits)
    mal_folds.to_csv(a.out / "malignancy_shift_folds.csv", index=False)

    mal_img = df[df["is_malignant"]]
    ref0 = np.isin(mel_arr_urg0[df["is_malignant"].to_numpy()], ["urgent", "routine"])
    by_les = pd.Series(ref0, index=mal_img.index).groupby(mal_img["lesion_id"])
    k_any, k_all, n_les = int(by_les.any().sum()), int(by_les.all().sum()), int(by_les.ngroups)

    summary = {
        "data": {"predictions": str(a.predictions), "validation_images": n, "validation_lesions": int(df["lesion_id"].nunique()),
                 "test_split_read": False,
                 "columns_read_from_split_file": ["image_id", "lesion_id", "split"]},
        "resampling": overlap_stats(df, splits) | {
            "structure": "50 repeats x StratifiedGroupKFold(2), stratified by diagnosis, grouped by lesion; the two halves of a repeat are disjoint and cover every lesion once; different repeats reuse the same lesions, so the 100 held-out halves are NOT independent"},
        "fairness_checks": {"same_splits_for_all_procedures": True, "same_urgency_table": True,
                            "denominator": "all images of the held-out half (image-level, as DERM-15)",
                            "malignant_referred_by_melanoma_shift": {f"{s:+.3f}": round(float(v), 4) for s, v in zip(MEL_SHIFTS, mal_change)}},
        "melanoma_procedures": summarise(mel_folds, n),
        "infeasibility": {"A_infeasible_halves": len(inf_a), "B_infeasible_halves": len(inf_b),
                          "infeasible_for_both": len(inf_a & inf_b), "only_A": len(inf_a - inf_b), "only_B": len(inf_b - inf_a),
                          "reasons": infeasible.groupby(["procedure", "reason"]).size().rename("halves").reset_index().to_dict("records"),
                          "train_mal_images_infeasible_vs_feasible": {
                              p: {"infeasible": pct(strict[(strict.procedure == p) & ~strict.feasible]["train_mal_images"]),
                                  "feasible": pct(strict[(strict.procedure == p) & strict.feasible]["train_mal_images"])} for p in PROCEDURES},
                          "train_unreferred_malignant_images_infeasible_vs_feasible": {
                              p: {"infeasible": pct(strict[(strict.procedure == p) & ~strict.feasible]["train_unreferred_malignant_images"]),
                                  "feasible": pct(strict[(strict.procedure == p) & strict.feasible]["train_unreferred_malignant_images"])} for p in PROCEDURES},
                          "train_mel_lesions_infeasible_vs_feasible": {
                              p: {"infeasible": pct(strict[(strict.procedure == p) & ~strict.feasible]["train_mel_lesions"]),
                                  "feasible": pct(strict[(strict.procedure == p) & strict.feasible]["train_mel_lesions"])} for p in PROCEDURES}},
        "paired_A_vs_B_on_halves_feasible_for_both": {"halves": int(len(paired)),
                                                      "B_minus_A_mel_urgent": pct(paired["B"] - paired["A"])},
        "lesion_bootstrap_of_whole_procedure": lesion_bootstrap(df, mel_arr, n_boot=a.n_boot),
        "fixed_rule_sampling_uncertainty_full_validation": {
            f"{sh:+.3f}": cluster_bootstrap_rate(mel_arr.urgent[mel_arr.is_mel, mel_arr.shifts.index(sh)],
                                                 df["lesion_id"].to_numpy()[mel_arr.is_mel])
            for sh in (0.0, -0.05, -0.075)},
        "melanoma_urgent_lesion_level_definitions": melanoma_lesion_definitions(df, mel_arr),
        "selection_optimism": selection_optimism(mel_arr, splits),
        "nadeau_bengio_assumption_check": within_repeat_correlation(mel_folds),
        "malignant_referral": {
            "image_level_current": {"k": int(ref0.sum()), "n": int(len(ref0)), "rate": round(float(ref0.mean()), 4),
                                    "wilson95": [round(x, 4) for x in wilson_interval(int(ref0.sum()), int(len(ref0)))]},
            "lesion_level_any_image_referred": {"k": k_any, "n": n_les, "rate": round(k_any / n_les, 4)},
            "lesion_level_all_images_referred": {"k": k_all, "n": n_les, "rate": round(k_all / n_les, 4)},
            "lesion_level_any_wilson95": [round(x, 4) for x in wilson_interval(k_any, n_les)],
            "lesion_level_all_wilson95": [round(x, 4) for x in wilson_interval(k_all, n_les)],
            "lesion_weighted_share_of_images_referred": round(float(by_les.mean().mean()), 4),
            "image_level_lesion_bootstrap": cluster_bootstrap_rate(ref0, mal_img["lesion_id"].to_numpy()),
            "malignant_lesions_with_more_than_one_image": int((by_les.count() > 1).sum()),
            "note": "O2 says 'malignant lesions'; the implemented count (DERM-15) is per image. Which definition is meant needs a decision; nothing is changed here.",
            "cases": "malignant_not_referred.csv",
            "malignancy_shift_proposal": summarise(mal_folds.assign(policy="nested"), n)}}
    (a.out / "audit_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("resampling", "infeasibility", "paired_A_vs_B_on_halves_feasible_for_both")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
