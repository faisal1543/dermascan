"""DERM-32 prediction stage: run one split through the frozen live path and save the raw per-image outcomes.

Each image is read as bytes and passed through the same code the API runs: `EnsemblePredictor.c1` (decode,
EXIF, transform, CNN, temperature, OOD gate, Grad-CAM) and then `TriageEngine.assess` (contract C2). Nothing is
scored here. The CSV is saved first, and `evaluation.score` computes the metrics afterwards (protocol section 2,
step 5).

Outcome per image (protocol section 3):
- invalid_input: the bytes do not decode (perception.imageio.decode_rgb raises).
- technical_failure: reading the file, C1 or C2 raised, or C1 probabilities are invalid, after one retry. The
  error is saved.
- cannot_assess: the gate refused (C2 urgency "cannot_assess"); ood_reason says why.
- assessed: everything else.

Usage (validation dry run on the demo laptop or Kaggle, where the weights and images are):
    python -m evaluation.predict --split val --spec weights/single-resnet18-baseline-none.json \
        --images <dir of ISIC_*.jpg> --metadata <HAM10000_metadata.csv> --out results/derm32_dry_run/live
The test split also needs --confirm "<CONFIRM_PHRASE>" and the recorded approval (evaluation/guard.py).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd

from evaluation.guard import TEST_RUN, claim_run, sha256_file, split_rows
from reasoning.fuzzy import CLASSES, TriageEngine

CONTEXT = ("age", "sex", "localization")
COLUMNS = (["image_id", "status", "error", "ood_reason", "ood_score"] + [f"p_{c}" for c in CLASSES]
           + ["p_malignant", "entropy", "model_version", "urgency", "score", "rules", "seconds"] + list(CONTEXT))


def valid_probs(c1: dict) -> bool:
    p = c1.get("probs") or {}
    vals = [p.get(c) for c in CLASSES]
    if any(v is None or not math.isfinite(float(v)) or not 0 <= float(v) <= 1 for v in vals):
        return False
    return abs(sum(float(v) for v in vals) - 1.0) <= 1e-3


def predict_one(image_id: str, read_bytes, decode, predictor, engine, context: dict, retries: int = 1) -> dict:
    row = {"image_id": image_id, "status": None, "error": None} | {k: context.get(k) for k in CONTEXT}
    t0 = time.perf_counter()
    try:
        data = read_bytes(image_id)
    except Exception as e:  # unreadable file: an infrastructure fault, not the model's
        return row | {"status": "technical_failure", "error": f"read: {type(e).__name__}: {e}"}
    try:
        decode(data)
    except Exception as e:
        return row | {"status": "invalid_input", "error": f"decode: {type(e).__name__}: {e}"}
    last_error = None
    for _ in range(retries + 1):
        try:
            c1 = predictor.c1(data)
            in_dist = c1.get("in_distribution", True)
            if in_dist and not valid_probs(c1):
                raise ValueError("C1 probabilities are missing, out of [0, 1] or do not sum to 1")
            age, site = context.get("age"), context.get("localization")
            c2 = engine.assess(c1, age=None if age is None or (isinstance(age, float) and math.isnan(age)) else age,
                               site=site)
            break
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
    else:
        return row | {"status": "technical_failure", "error": last_error, "seconds": time.perf_counter() - t0}
    probs = c1.get("probs") or {}
    applied = [f["id"] for f in c2.get("fired_rules", []) if f.get("applied", True)]
    return row | {f"p_{c}": probs.get(c) for c in CLASSES} | {
        "status": "cannot_assess" if c2["urgency"] == "cannot_assess" else "assessed",
        "ood_reason": c1.get("ood_reason"), "ood_score": c1.get("ood_score"),
        "p_malignant": c1.get("p_malignant"), "entropy": c1.get("entropy"),
        "model_version": c1.get("model_version"), "urgency": c2["urgency"], "score": c2.get("score"),
        "rules": ";".join(applied), "seconds": round(time.perf_counter() - t0, 4)}


def run(image_ids, read_bytes, decode, predictor, engine, context_of) -> pd.DataFrame:
    rows = [predict_one(i, read_bytes, decode, predictor, engine, context_of(i)) for i in image_ids]
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--spec", type=Path, required=True, help="frozen model spec (weights/*.json)")
    ap.add_argument("--rules", type=Path, default=None, help="frozen rule file (default: the active rules)")
    ap.add_argument("--images", type=Path, required=True, help="folder holding <image_id>.jpg")
    ap.add_argument("--metadata", type=Path, required=True, help="HAM10000 metadata CSV (age, sex, localization)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--confirm", default=None, help="test split only: the confirmation phrase")
    a = ap.parse_args(argv)

    if a.split == "test" and a.out.resolve() != TEST_RUN.resolve():
        raise SystemExit(f"test outputs go to {TEST_RUN} only")
    if a.split == "val" and a.out.resolve() == TEST_RUN.resolve():
        raise SystemExit("validation outputs must not be written to the test-run folder")
    rows = split_rows(a.split, confirm=a.confirm)  # the seal is checked here, before anything is read
    if a.split == "test":
        claim_run(a.out, "predict")

    from perception.ensemble import EnsemblePredictor, load_spec  # torch is only needed for a real run
    from perception.imageio import decode_rgb

    predictor = EnsemblePredictor(load_spec(a.spec))
    engine = TriageEngine(a.rules) if a.rules else TriageEngine()
    meta = pd.read_csv(a.metadata, usecols=["image_id", *CONTEXT]).drop_duplicates("image_id")
    wanted = {r["image_id"] for r in rows}
    meta = meta[meta["image_id"].isin(wanted)].set_index("image_id")  # context only; labels come from splits.csv
    context_of = lambda i: meta.loc[i].to_dict() if i in meta.index else {}
    read_bytes = lambda i: (a.images / f"{i}.jpg").read_bytes()

    df = run([r["image_id"] for r in rows], read_bytes, decode_rgb, predictor, engine, context_of)
    a.out.mkdir(parents=True, exist_ok=True)
    csv_path = a.out / f"{a.split}_outcomes.csv"
    df.to_csv(csv_path, index=False)
    (a.out / f"{a.split}_predict_run.json").write_text(json.dumps({
        "split": a.split, "images": len(df), "by_status": df["status"].value_counts().to_dict(),
        "spec": str(a.spec), "spec_sha256": sha256_file(a.spec), "rules_version": engine.version,
        "outcomes_sha256": sha256_file(csv_path)}, indent=2))
    print(df["status"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
