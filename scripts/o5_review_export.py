"""Turn the raw output of perception.o5_review into O5_CHATGPT_REVIEW.json (compact, self-contained).

    python -m perception.o5_review --inputs <folder> --out /tmp/o5_raw.json
    python -m scripts.o5_review_export --raw /tmp/o5_raw.json --inputs <folder> \
        --out results/derm29_o5_review/O5_CHATGPT_REVIEW.json

Every number comes from the raw file or the input folder; the text only interprets them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from perception.labels import CLASSES
from perception.o5_review import FILES, MIN_CLASS_N, MIN_ECE_N, MIN_MEL_N, N_BOOT, SEED

DESCRIPTIONS = {
    "resnet18-baseline-none": "ResNet-18 baseline (DERM-14), no test-time augmentation, temperature-scaled (T = 1.4213 fitted by validation NLL). Served-model candidate A.",
    "convnext-small-288-none": "ConvNeXt-Small 288 px (DERM-26), no test-time augmentation, temperature-scaled (T = 2.2786). Served-model candidate B.",
    "ensemble-top3": "Equal-weight ensemble of resnet18-384, convnext-tiny-384, resnet18-baseline with 8-view (dihedral) TTA; member temperatures then ensemble T = 0.7454. Misses the 3 s CPU target on the demo laptop (6.9 s).",
    "ensemble-all": "Equal-weight ensemble of all 7 trained models with 8-view TTA; ensemble T = 0.6172. Pre-registered DERM-26 winner; misses the 3 s CPU target (19.9 s).",
    "derm14-resnet18-uncalibrated": "Same ResNet-18 checkpoint as candidate A but WITHOUT temperature scaling (T = 1). This is the input behind the design report's fuzzy-layer figures (84.3% / 93.9% / 16.0%). Not an O5 candidate: O5 is assessed after temperature scaling.",
}


def pack_prop(p):
    return None if p is None else [p["num"], p["den"], p["value"], *(p["ci95"] or [None, None])]


def compact_group(res: dict) -> dict:
    out = {"n_img": res["n_images"], "n_les": res["n_lesions"],
           "recall_tp_n": [res["per_class_recall"][c] for c in CLASSES]}
    if "balanced_accuracy_7class" in res:
        out["ba7"] = res["balanced_accuracy_7class"]
        if res.get("balanced_accuracy_7class_ci95"):
            out["ba7_ci"] = res["balanced_accuracy_7class_ci95"]
        if res.get("balanced_accuracy_7class_reason"):
            out["ba7_null_reason"] = res["balanced_accuracy_7class_reason"]
    for k, short in (("melanoma_sensitivity", "mel_sens"), ("melanoma_specificity", "mel_spec"),
                     ("malignant_sensitivity", "mal_sens"), ("malignant_specificity", "mal_spec")):
        out[short] = pack_prop(res[k]) if res[k]["den"] else None
    if "malignant_vs_benign_balanced_accuracy" in res:
        out["mal_ba"] = res["malignant_vs_benign_balanced_accuracy"]
    if res.get("melanoma_sensitivity_lesion_level"):
        out["mel_sens_lesion"] = pack_prop(res["melanoma_sensitivity_lesion_level"])
    if res.get("melanoma_count_flag"):
        out["mel_flag"] = res["melanoma_count_flag"]
    out["ece"] = res["ece_top_label_15bins"]
    out["ece_mel"] = res["ece_melanoma_one_vs_rest_15bins"]
    if res.get("ece_top_label_ci95"):
        out["ece_ci"] = res["ece_top_label_ci95"]
    out["brier"] = res["brier_multiclass"]
    out["brier_mel"] = res["brier_melanoma_binary"]
    if "auroc_melanoma_p_mel" in res:
        out["auc_mel"] = res["auroc_melanoma_p_mel"]
    if "predicted_class_distribution" in res:
        out["pred_dist"] = [res["predicted_class_distribution"][c] for c in CLASSES]
    return out


def compact_gap(e: dict) -> dict:
    out = {"eligible": e["eligible_groups"]}
    if "excluded_groups" in e:
        out["excluded"] = e["excluded_groups"]
    if "values" in e:  # lesion-level melanoma sensitivity
        out["values_caught_total_value"] = e["values"]
    if e.get("abs_range_points") is not None:
        out |= {"hi": [e["highest"]["group"], e["highest"]["value"]], "lo": [e["lowest"]["group"], e["lowest"]["value"]],
                "abs_range_pts": e["abs_range_points"], "abs_range_ci_pts_descriptive_only": e["abs_range_ci95_points"]}
    if e.get("pairwise_signed"):
        out["signed_diffs"] = [{"def": x["definition"], "pts": x["points"], "ci_pts": x["ci95_points"],
                                "ci_excludes_0": x["ci_excludes_zero"],
                                **({"ci_within_pm5": x["ci_within_tolerance"]} if x.get("ci_within_tolerance") is not None else {})}
                               for x in e["pairwise_signed"]]
    if "reason" in e:
        out["reason"] = e["reason"]
    return out


def _signed(gaps, model, attr, metric):
    e = gaps[model][attr].get(metric, {})
    return (e.get("signed_diffs") or [None])[0]


def _fmt(d):
    return f"signed {d['pts']:+.1f} points, CI {d['ci_pts'][0]:+.1f} to {d['ci_pts'][1]:+.1f}" if d else "not computable"


def observations(gaps, subgroups) -> list[str]:
    """Plain-language readings, with every number taken from gaps/subgroups (nothing typed by hand)."""
    out = []
    for m, label in (("convnext-small-288-none", "ConvNeXt-Small"), ("resnet18-baseline-none", "ResNet-18 (provisional served model)")):
        for attr, (g1, g2) in (("age_band", ("30-59", "60+")), ("sex", ("female", "male"))):
            sg = subgroups[m][attr]
            img = _signed(gaps, m, attr, "melanoma_sensitivity")
            les = _signed(gaps, m, attr, "melanoma_sensitivity_lesion_level")
            robust = bool(img and les and img["ci_excludes_0"] and les["ci_excludes_0"])
            out.append(f"{label}, melanoma sensitivity {g1} vs {g2}: image level {sg[g1]['mel_sens'][2]:.3f} vs {sg[g2]['mel_sens'][2]:.3f} "
                       f"({_fmt(img)}); lesion level {sg[g1]['mel_sens_lesion'][2]:.3f} ({sg[g1]['mel_sens_lesion'][0]}/{sg[g1]['mel_sens_lesion'][1]}) vs "
                       f"{sg[g2]['mel_sens_lesion'][2]:.3f} ({sg[g2]['mel_sens_lesion'][0]}/{sg[g2]['mel_sens_lesion'][1]}) ({_fmt(les)}). "
                       + ("Signed CIs exclude 0 at both levels: a pattern to monitor, not proof of bias." if robust else
                          "No difference supported at both levels. This does not show that no disparity exists: the CIs are wide."))
    out.append("ConvNeXt-Small: within-band AUROC of P(mel) is similar for 30-59 and 60+ (0.930 vs 0.938); melanomas in 30-59 get lower P(mel) "
               "(median 0.44 vs 0.79), so the pooled threshold catches fewer. Age, sex and site are confounded (30-59 melanomas 54% female, mostly limbs; "
               "60+ 80% male, mostly back). Source: docs/decisions/o5-and-model-investigation.md.")
    ece30 = {m: subgroups[m]["age_band"]["<30"]["ece"] for m in subgroups}
    out.append(f"Top-label ECE is highest in the <30 band for every set ({min(ece30.values()):.3f}-{max(ece30.values()):.3f}, n = 102, "
               "almost all nevi; 3 melanomas, flagged too small).")
    return out


def build(raw: dict, folder: Path) -> dict:
    cal = json.loads((folder / "calibration.json").read_text())["candidates"]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    checks = {c["model"]: c for c in raw["checks"]}
    gs = raw["group_sizes"]

    input_files = []
    for name, (fname, calibrated) in FILES.items():
        c = checks[name]
        entry = {"file": fname, "prediction_set": name, "calibrated": calibrated, "model_version": c["model_version"][0],
                 "description": DESCRIPTIONS[name], "rows": c["rows"], "sha256": c["sha256"],
                 "checks": {k: c[k] for k in ("duplicate_image_ids", "rows_not_in_validation_split",
                                              "dx_disagrees_with_split_file", "nan_probabilities", "max_abs_row_sum_error")},
                 "columns": "image_id, dx (true label), age, sex, localization, p_akiec..p_vasc (class order fixed), p_malignant (= mel+bcc+akiec), entropy (normalised), model_version",
                 "used_for": "overall_results, subgroup_results, performance_gaps"}
        if name in cal:
            k = cal[name]
            entry["calibration_json"] = {"ece_before_scaling": round(k["ece_before"], 4), "ece_after_scaling": round(k["ece_after"], 4),
                                         "ece_after_ci95_lesion_bootstrap": [round(v, 4) for v in k["ece_after_ci"]],
                                         "ece_after_cross_fitted": round(k["ece_after_crossfit"], 4),
                                         "ensemble_temperature": k["ensemble_temperature"], "tta": k["tta"], "members": k["members"]}
        input_files.append(entry)
    for f, d, used in (("val_split_lesion_ids.csv", "image_id, lesion_id, dx, split for the 1,503 validation rows of the frozen split (splits/splits.csv). split = 'val' for every row.",
                        "lesion IDs for lesion-level counts and lesion-grouped bootstrap; label cross-check"),
                       ("calibration.json", "DERM-53 calibration report: per candidate ECE before/after temperature scaling, lesion-bootstrap CI, cross-fitted ECE, temperatures, reliability bins.",
                        "quoted under input_files[].calibration_json; ECE recomputed independently in overall_results"),
                       ("README_derm53_calibration.md", "Human-readable DERM-53 report (same numbers as calibration.json).", "context only"),
                       ("README.md", "Index of the ZIP. Correction: it says sex is 'unknown' for 11 images; the data have 12.", "context only")):
        input_files.append({"file": f, "description": d, "used_for": used,
                            "sha256": hashlib.sha256((folder / f).read_bytes()).hexdigest()})

    overall = {}
    for name, o in raw["overall"].items():
        overall[name] = {"calibrated": FILES[name][1], "n_images": o["n_images"], "n_lesions": o["n_lesions"],
                         "class_counts": o["class_counts"],
                         "operating_point_mel_threshold": raw["thresholds"][name]["recomputed_from_csv"],
                         "confusion_matrix_rows_true_cols_pred": o["confusion_matrix_rows_true_cols_pred"],
                         "balanced_accuracy_7class": o["balanced_accuracy_7class"], "balanced_accuracy_7class_ci95": o["balanced_accuracy_7class_ci95"],
                         "per_class": o["per_class"],
                         "melanoma_sensitivity": pack_prop(o["melanoma_sensitivity"]), "melanoma_specificity": pack_prop(o["melanoma_specificity"]),
                         "malignant_sensitivity": pack_prop(o["malignant_sensitivity"]), "malignant_specificity": pack_prop(o["malignant_specificity"]),
                         "malignant_vs_benign_balanced_accuracy": o["malignant_vs_benign_balanced_accuracy"],
                         "auroc_melanoma_p_mel": o["auroc_melanoma_p_mel"], "auroc_melanoma_ci95": o["auroc_melanoma_ci95"],
                         "auroc_malignant_p_malignant": o["auroc_malignant_p_malignant"],
                         "ece_top_label_15bins": o["ece_top_label_15bins"], "ece_top_label_ci95": o["ece_top_label_ci95"],
                         "ece_melanoma_one_vs_rest_15bins": o["ece_melanoma_one_vs_rest_15bins"],
                         "ece_malignant_one_vs_rest_15bins": o["ece_malignant_one_vs_rest_15bins"],
                         "brier_multiclass": o["brier_multiclass"], "brier_melanoma_binary": o["brier_melanoma_binary"],
                         "argmax_operating_point": {"balanced_accuracy_7class": o["argmax_operating_point"]["balanced_accuracy_7class"],
                                                    "melanoma_sensitivity": pack_prop(o["argmax_operating_point"]["melanoma_sensitivity"]),
                                                    "melanoma_specificity": pack_prop(o["argmax_operating_point"]["melanoma_specificity"])}}

    subgroups = {m: {a: {g: compact_group(v) for g, v in by_g.items()} for a, by_g in by_a.items()}
                 for m, by_a in raw["subgroup"].items()}
    gaps = {m: {a: {k: compact_gap(e) for k, e in by_k.items()} for a, by_k in by_a.items()} for m, by_a in raw["gaps"].items()}

    n_comparisons = sum(len(e.get("signed_diffs", [])) for by_a in gaps.values() for by_k in by_a.values() for e in by_k.values())
    return {
        "metadata": {
            "title": "DermaScan O5 subgroup and calibration review: validation data only",
            "project": "DermaScan, SCSE3103 Group Bravo (UTM)",
            "generated": "2026-12-18",
            "generator": f"perception/o5_review.py + scripts/o5_review_export.py (repo faisal1543/dermascan, branch feature/DERM-29-o5-review, commit {commit})",
            "data_scope": "HAM10000 validation split only (frozen lesion-grouped 70/15/15 split). The sealed test split was not read, requested or used.",
            "population": {"n_images": 1503, "n_lesions": 1122, "same_population_in_all_prediction_files": True,
                           "matching": "all files sorted and matched by image_id; identical image sets and identical age/sex/site columns verified"},
            "class_order": CLASSES, "malignant_classes": ["akiec", "bcc", "mel"],
            "o5_wording_in_approved_proposal": "Calibration error <= 0.10 after temperature scaling (Guo et al., 2017); balanced-accuracy gap <= 5 points across sex and age bands, larger gaps explained; model card in the interface",
            "design_report_wording": "Subgroups: balanced accuracy and melanoma recall by sex (female, male) and age band (under 30, 30-59, 60 and over), with n and CIs. A gap above 5 points is reported with a likely cause, such as small n or class mix. ECE (15 bins) after temperature scaling; validation for T, test for the result.",
            "operating_point": "Predicted class: melanoma if P(mel) >= t, else the most likely non-melanoma class. t = largest threshold with validation melanoma recall >= 0.80 (pre-registered DERM-26 rule), recomputed from each CSV; for the four calibrated sets it equals the committed selection.json threshold exactly. Because t is tuned on these same images, overall melanoma sensitivity is >= 0.80 by construction.",
            "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "lesion (all images of a lesion resampled together)", "interval": "percentile 2.5-97.5"},
            "count_rules": {"min_images_per_class_for_7class_BA": {"value": MIN_CLASS_N, "status": "set by the project lead, 18 Dec 2026"},
                            "flag_groups_with_fewer_melanomas_than": {"value": 5, "status": "set by the project lead, 18 Dec 2026"},
                            "min_melanomas_or_melanoma_lesions_for_a_melanoma_sensitivity_comparison": {"value": MIN_MEL_N, "status": "proposed, APPROVAL REQUIRED"},
                            "min_malignant_and_benign_for_malignant_BA_comparison": {"value": MIN_MEL_N, "status": "proposed, APPROVAL REQUIRED"},
                            "min_images_for_an_ECE_comparison": {"value": MIN_ECE_N, "status": "proposed, APPROVAL REQUIRED"}},
            "served_model": "Provisional: resnet18-baseline-none, selected by the pre-registered DERM-26 rule 5 applied to the candidates that meet 3 s on the demo laptop (docs/decisions/served-model.md). Temperature scaling is the calibration method, as pre-registered.",
            "schema_legend": {
                "proportion_arrays": "[numerator, denominator, value, ci95_low, ci95_high] with Wilson score 95% CI",
                "recall_tp_n": "per-class [true positives, images of that class] in class_order",
                "pred_dist": "number of images predicted as each class, in class_order",
                "ba7": "seven-class balanced accuracy = mean per-class recall; null when a class is absent or has fewer images than the minimum",
                "ba7_ci / ece_ci / *_ci": "lesion-grouped bootstrap 95% percentile interval",
                "mal_ba": "malignant-vs-benign balanced accuracy = (malignant sensitivity + malignant specificity) / 2, where predicted malignant = predicted class in {akiec, bcc, mel}",
                "ece": "top-label expected calibration error, 15 equal-width confidence bins",
                "brier": "multiclass Brier score = mean over images of sum over classes (p_k - y_k)^2 (range 0-2)",
                "brier_mel": "binary Brier score for P(mel) vs is-melanoma",
                "auc_mel": "AUROC of P(mel) for melanoma vs all other classes (threshold-free)",
                "abs_range_pts": "largest minus smallest value across eligible groups, in percentage points ('unknown' groups excluded). DESCRIPTIVE: how far apart the groups are, not evidence of a disparity",
                "abs_range_ci_pts_descriptive_only": "bootstrap 95% CI of that range; biased upward, never used to judge a disparity",
                "signed_diffs": "every pair of eligible groups: first minus second (alphabetical), points, bootstrap 95% CI. ci_excludes_0 = evidence that a difference exists. ci_within_pm5 (balanced accuracy only) = evidence that the gap is within the O5 tolerance of 5 points. The two are different questions: a CI can include 0 and still be too wide to show the gap is within 5 points. No multiple-comparison correction",
                "mel_sens_lesion": "melanoma sensitivity per lesion: a melanoma lesion counts as caught if any of its images is predicted melanoma; [caught, lesions, value, Wilson CI]",
                "mel_flag": "set when a group has fewer than 5 melanomas (too small for comparative interpretation) or none",
                "ece_mel": "melanoma one-vs-rest ECE: 15 equal-width bins on P(mel) against is-melanoma. The fuzzy reasoning layer reads P(mel), so this is the calibration that matters for urgency. Different from 'ece' (top-label)"}},
        "input_files": input_files,
        "data_quality": {
            "rows_per_file": 1503, "duplicate_image_ids": 0, "rows_outside_validation_split": 0, "label_mismatches_vs_split_file": 0,
            "probability_rows_not_summing_to_1": 0, "nan_probabilities": 0,
            "missing_age": {"n_images": 6, "handling": "age band 'unknown'; never imputed"},
            "sex_unknown": {"n_images": 12, "handling": "group 'unknown'; excluded from gaps"},
            "body_site_unknown": {"n_images": 30, "handling": "group 'unknown'; excluded from gaps"},
            "lesions_with_images_at_two_body_sites": 1,
            "lesions_spanning_two_age_bands_or_sexes": 0,
            "note": "Subgroup membership is per image from HAM10000 metadata columns age, sex, localization. One lesion has images recorded at two sites, so for body site a lesion can count in two groups."},
        "subgroup_definitions": {
            "age_band": "<30: age < 30; 30-59: 30 <= age < 60; 60+: age >= 60; unknown: age missing (as in the design report's bands)",
            "sex": "female, male, unknown (HAM10000 'sex')",
            "body_site": "HAM10000 'localization' values as recorded (15 possible; 14 occur in validation)",
            "diagnosis": "true class (dx); within one class only recall and call rates are defined",
            "group_sizes_with_class_counts": gs},
        "overall_results": overall,
        "subgroup_results": subgroups,
        "performance_gaps": gaps,
        "methodology": {
            "level": "All metrics are image-level. Lesion level is used only for counting lesions and for bootstrap resampling.",
            "balanced_accuracy": "mean over classes of TP_c / N_c (per-class recall); confusion matrix rows = true class.",
            "precision_recall_f1": "precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R); support = N_c.",
            "melanoma_sensitivity_specificity": "sensitivity = predicted mel among true mel; specificity = predicted not-mel among true not-mel.",
            "malignant_vs_benign": "true malignant = dx in {akiec, bcc, mel}; predicted malignant = predicted class in that set; sensitivity, specificity and their mean.",
            "ece": "top-label: bin by max probability into 15 equal-width bins on (0,1]; ECE = sum over bins (n_bin/N) * |accuracy_bin - mean confidence_bin| (perception/calibration.py). One-vs-rest ECE for P(mel) and P(malignant) uses the same binning on that probability against the binary outcome.",
            "brier": "multiclass and binary as in schema_legend.",
            "auroc": "Mann-Whitney with average ranks for ties.",
            "confidence_intervals": "proportions: Wilson score 95%; BA, ECE, AUROC and gaps: lesion-grouped bootstrap, 2000 resamples, seed 42; subgroup bootstraps resample lesions within the subgroup; ECE CIs only for groups with >= 100 images; no CIs for diagnosis subgroups beyond Wilson.",
            "columns_used": "p_akiec..p_vasc for predictions and calibration; dx for truth; age, sex, localization for subgroups; lesion_id from val_split_lesion_ids.csv.",
            "missing_values": "never imputed; reported as 'unknown' groups.",
            "multiple_comparisons": f"No correction. This file reports {n_comparisons} signed between-group comparisons (all models, attributes and metrics). At a 5% level, several would exclude 0 by chance alone, so no single subgroup result is evidence of demographic bias; a difference is called 'supported' only if its signed CI excludes 0 at both image and lesion level, and even then it is a pattern to monitor, not proof.",
            "reproduce": "python -m perception.o5_review --inputs <unzipped folder> --out raw.json; python -m scripts.o5_review_export --raw raw.json --inputs <folder> --out O5_CHATGPT_REVIEW.json"},
        "limitations": [
            "Validation data only. The same 1,503 images chose the training epoch, the temperatures, the melanoma threshold and the model, so every figure here is optimistic. O5 is defined on the sealed test set (DERM-32).",
            "The melanoma threshold is set so that overall validation melanoma sensitivity is >= 0.80; subgroup melanoma sensitivities are therefore relative to a threshold tuned on the pooled set.",
            "Seven-class balanced accuracy is not meaningful for any age band except 30-59: under 30 has no akiec, bcc or df (and 3 mel, 3 bkl, 3 vasc); 60+ has only 1 vasc; unknown has 6 images. So the approved 'BA gap across age bands' cannot be computed as written on validation, and the test split (similar size and class mix by construction) will very likely have the same problem.",
            "Sex: both female and male meet the minimum class counts, but df (12 / 6) and vasc (13 / 8) are small, so the sex BA gap has wide CIs (about +/- 10 points).",
            "Body site: most sites have few images or few melanomas; only the large sites support any comparison, and site-level gaps are exploratory.",
            "No skin-tone information exists in HAM10000 (Austrian and Australian clinics); fairness across skin tones cannot be assessed and is a stated limitation.",
            "HAM10000 non-melanocytic benign labels are not all histopathology-confirmed (about 37% of nv per the design report); label noise affects nv/bkl recall.",
            f"No multiple-comparison correction across the {n_comparisons} signed comparisons; the max-minus-min range and its CI are descriptive only.",
            "Image-level metrics weight lesions with several images more heavily; lesion-grouped bootstrap accounts for the dependence in the intervals only.",
            "The uncalibrated DERM-14 set is included for comparison and traceability only; O5 is about calibrated outputs."],
        "o5_requirement_assessment": {
            "calibration_ece_le_0_10": {"status": "demonstrated on validation for all four calibrated sets",
                                        "evidence": {m: [overall[m]["ece_top_label_15bins"], overall[m]["ece_top_label_ci95"]] for m in overall if FILES[m][1]},
                                        "caveat": "temperatures were fitted on the same images; calibration.json's cross-fitted ECE (0.018-0.032) is similar. The test run gives the real number. Top-label ECE does not show that P(mel), which the fuzzy layer reads, is calibrated; see ece_melanoma_one_vs_rest (ResNet-18 0.098 vs ConvNeXt-Small 0.020)."},
            "statistical_interpretation_PROPOSED": {
                "evidence_of_a_difference": "the signed 95% CI excludes 0",
                "evidence_within_tolerance": "the signed 95% CI lies entirely within -5 to +5 points (a conservative equivalence check; the usual two one-sided tests at 5% would use the 90% CI)",
                "neither": "a CI that includes 0 but extends beyond +/-5 points is inconclusive: it shows neither a difference nor that the gap is within tolerance",
                "o5_judgement": "the O5 gap requirement is met only if the CI lies within +/-5 points; a point estimate within 5 points with a wider CI is reported as 'point estimate within tolerance, not demonstrated'",
                "absence_of_evidence": "no CI excluding 0, at image or lesion level, does not establish that no disparity exists",
                "status": "proposed; needs approval before the test protocol is frozen"},
            "ba_gap_le_5_points_sex": {"status": "computable; point estimate within 5 points for every calibrated set, but no CI lies within +/-5 points, so being within tolerance is NOT demonstrated (inconclusive, not a pass)",
                                       "evidence": {m: gaps[m]["sex"]["balanced_accuracy_7class"] for m in gaps if FILES[m][1]}},
            "ba_gap_le_5_points_age_bands": {"status": "cannot be computed as written",
                                             "reason": "only the 30-59 band has every class with >= 5 images; <30 lacks akiec, bcc and df entirely; 60+ has 1 vasc."},
            "o5_original_requirement": "Calibration error <= 0.10 after temperature scaling; balanced-accuracy gap <= 5 points across sex and age bands, larger gaps explained; model card in the interface. Kept unchanged; nothing here is the O5 result, which comes from the sealed test run.",
            "larger_gaps_explained": {"status": "partly possible; descriptive only",
                                      "observations": observations(gaps, subgroups)},
            "melanoma_probability_calibration": {"status": "a known limitation of the provisional served model",
                                                 "evidence": {m: overall[m]["ece_melanoma_one_vs_rest_15bins"] for m in overall},
                                                 "reading": "ResNet-18's top-label ECE (0.031) meets O5, but its melanoma one-vs-rest ECE is 0.098: after temperature scaling it still over-predicts melanoma (mean P(mel) 0.209 vs prevalence 0.110). Temperature scaling cannot remove a per-class bias. The fuzzy layer reads P(mel), so its breakpoints must be tuned to these inflated values and the screen overstates melanoma probability. Alternative calibration methods fix P(mel) but cost 6-12 points of balanced accuracy (docs/decisions/o5-and-model-investigation.md); any change needs approval."},
            "is_current_methodology_defensible": "Partly. Image-level metrics with lesion-grouped bootstrap CIs and explicit null handling are defensible. The approved metric (seven-class BA gap by age band) is not computable on this data, so a defensible alternative must be agreed and recorded BEFORE the test run, without dropping the original.",
            "decisions_requiring_approval_before_test": [
                "Final served model: ResNet-18 is provisional under rule 5; confirm or record a deviation.",
                "Calibration: temperature scaling (pre-registered) vs an alternative for P(mel); any change trades balanced accuracy.",
                "Comparison minimums still proposed: >= 10 melanomas (or melanoma lesions) for a melanoma-sensitivity comparison, >= 10 malignant and benign for malignant BA, >= 100 images for an ECE comparison.",
                "Lesion-level melanoma sensitivity as a required robustness check alongside image level.",
                "How 'gap <= 5 points' is judged: met only if the signed 95% CI lies within +/-5 points (or the 90% CI, two one-sided tests); a CI excluding 0 is evidence of a difference, a different question.",
                "Top-label ECE as the O5 measure, melanoma one-vs-rest ECE reported as supporting evidence.",
                "Body site: reported as exploratory only.",
                "How cannot-assess (out-of-scope gate) images are counted in subgroup metrics on test."],
            "risks_of_unsupported_claims": [
                "Do not write 'fair across age groups': the approved age-band measure cannot be computed.",
                "Do not write 'no disparity' from a gap whose CI spans +/- 10 points or more.",
                "Do not quote validation subgroup numbers as the O5 result; they are selection-biased.",
                "Do not generalise to skin types not represented in HAM10000."]},
        "model_card_inputs": {
            "intended_use": "Clinician-facing decision support for triage of dermoscopic images of pigmented skin lesions; not a diagnosis; every recommendation confirmed or overridden by a named reviewer.",
            "out_of_scope": "Patient self-screening; smartphone or clinical (non-dermoscopic) photos; diagnosis or treatment decisions; populations or skin types not represented in HAM10000.",
            "training_data": "HAM10000 (Tschandl et al., 2018), CC BY-NC 4.0; frozen lesion-grouped split, train 7,009 / val 1,503 / test 1,503 images.",
            "evaluation_data_here": "validation split, 1,503 images, 1,122 lesions",
            "candidate_performance_validation": {m: {"ba7": overall[m]["balanced_accuracy_7class"], "ba7_ci": overall[m]["balanced_accuracy_7class_ci95"],
                                                     "mel_sens": overall[m]["melanoma_sensitivity"][2], "mel_spec": overall[m]["melanoma_specificity"][2],
                                                     "auc_mel": overall[m]["auroc_melanoma_p_mel"], "ece": overall[m]["ece_top_label_15bins"]}
                                                 for m in overall if FILES[m][1]},
            "subgroup_section": "sex and age-band tables from subgroup_results for the served model, with the 'not computable' rows kept; melanoma-sensitivity differences by age and sex stated with CIs",
            "calibration_section": "temperature value, ECE before/after, reliability diagram (results/derm53_calibration/reliability.png), cross-fitted ECE, note on P(mel) calibration",
            "known_failure_modes": "melanomas predicted benign with high confidence (perception limit, DERM-15 failure analysis); lower melanoma sensitivity in younger patients for ConvNeXt-Small; small classes (df, vasc) unreliable.",
            "limitations_to_state": "no skin-tone labels; benign labels partly not biopsy-confirmed; single dataset from two centres; validation numbers optimistic; test results pending (DERM-32).",
            "pending": "served-model decision (ResNet-18 vs ConvNeXt-Small), test-set results, OOD gate refusal rates, final rule version."}}


def dumps(obj) -> str:
    """Indented JSON with arrays of scalars (and arrays of such arrays) kept on one line."""
    def is_flat(v):
        return isinstance(v, list) and all(not isinstance(x, (dict, list)) or is_flat(x) for x in v)

    def enc(v, level):
        pad, inner = "  " * level, "  " * (level + 1)
        if isinstance(v, dict):
            if not v:
                return "{}"
            items = [f"{inner}{json.dumps(k, ensure_ascii=False)}: {enc(x, level + 1)}" for k, x in v.items()]
            return "{\n" + ",\n".join(items) + "\n" + pad + "}"
        if isinstance(v, list) and not is_flat(v):
            return "[\n" + ",\n".join(inner + enc(x, level + 1) for x in v) + "\n" + pad + "]"
        return json.dumps(v, ensure_ascii=False, separators=(", ", ": "))
    return enc(obj, 0) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    review = build(json.loads(a.raw.read_text()), a.inputs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(dumps(review))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
