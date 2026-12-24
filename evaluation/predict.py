"""DERM-32 prediction stage: run one split through the frozen live path and save the raw per-image outcomes.

Each image is read as bytes and passed through the same code the API runs: `EnsemblePredictor.c1` (decode,
EXIF, transform, CNN, temperature, OOD gate, Grad-CAM) and then `TriageEngine.assess` (contract C2). Nothing is
scored here. The CSV is saved first, and `evaluation.score` computes the metrics afterwards (protocol section 2,
step 6).

Order of work (audit finding N1). Everything that can be wrong is checked BEFORE the one-time run is claimed:
1. the seal (test split only: approved protocol, approval record, confirmation phrase);
2. the freeze manifest against the spec, checkpoint, gate, rules, O2 definition, metadata, split file, code and
   package versions (evaluation/freeze.py);
3. the model, the gate and the rules load, and one generated picture goes through the whole path;
4. every image of the split is found exactly once in the --images folders, and has a metadata row;
5. the output folder is empty and writable.
Only then is the run marked as used. A failed check costs nothing and can be corrected.

Outcome per image (protocol section 3):
- invalid_input: the bytes do not decode (perception.imageio.decode_rgb raises).
- technical_failure: reading the file, C1 or C2 raised, or C1 probabilities are invalid, after one retry. The
  error is saved.
- cannot_assess: the gate refused (C2 urgency "cannot_assess"); ood_reason says why.
- assessed: everything else.
Rows are written to a .partial.csv as they are made, so an interruption loses nothing. The exit code is 0 only when
every image was processed without a technical failure or an undecodable file, 2 otherwise.

Usage (validation rehearsal, where the weights and images are). The Kaggle dataset keeps its images in two folders:
give both, or their parent.
    python -m evaluation.predict --split val --manifest results/derm32_rehearsal/manifest.json \\
        --spec weights/single-resnet18-baseline-none.json --mel-threshold 0.418356 \\
        --images <folder> [<folder> ...] --metadata <HAM10000_metadata.csv> --out results/derm32_rehearsal
The test split also needs --confirm "<CONFIRM_PHRASE>" and the recorded approval (evaluation/guard.py).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from evaluation.freeze import verify
from evaluation.guard import (MANIFEST, O2_DEFINITION, TEST_RUN, check_test_authorised, claim_run, sha256_file,
                              split_rows)
from reasoning.fuzzy import ACTIVE_RULES, CLASSES, TriageEngine

CONTEXT = ("age", "sex", "localization")
FAILED = ("technical_failure", "invalid_input")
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


def run(image_ids, read_bytes, decode, predictor, engine, context_of, partial: Path | None = None) -> pd.DataFrame:
    """One row per image. With `partial`, each row is on disk before the next image starts."""
    rows, writer, handle = [], None, None
    try:
        if partial is not None:
            handle = open(partial, "w", newline="", encoding="utf-8")
            writer = csv.DictWriter(handle, COLUMNS, extrasaction="ignore")
            writer.writeheader()
        for k, i in enumerate(image_ids, 1):
            rows.append(predict_one(i, read_bytes, decode, predictor, engine, context_of(i)))
            if writer is not None:
                writer.writerow(rows[-1])
                handle.flush()
                if k % 100 == 0:
                    print(f"{k}/{len(image_ids)} images", flush=True)
    finally:
        if handle is not None:
            handle.close()
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


# --- checks before the run is claimed ---------------------------------------------------------------

class PreflightError(RuntimeError):
    """A check failed before the run was claimed. Nothing was used up."""


def find_images(folders: list[Path], wanted: set[str], show_ids: bool = True) -> dict[str, Path]:
    """image_id -> file, looking in every folder and its subfolders. Raises unless every wanted image is found.

    The Kaggle copy holds each picture in two places, so copies are allowed when their sizes are equal. Only file
    names and sizes are read here. `show_ids=False` (test split) keeps image ids out of the messages."""
    missing_folders = [str(f) for f in folders if not Path(f).is_dir()]
    if missing_folders:
        raise PreflightError(f"image folder not found: {', '.join(missing_folders)}")
    found: dict[str, Path] = {}
    clash = set()
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.jpg")):
            if path.stem not in wanted:
                continue
            if path.stem in found and found[path.stem].stat().st_size != path.stat().st_size:
                clash.add(path.stem)
            found.setdefault(path.stem, path)
    absent = sorted(wanted - set(found))
    example = lambda ids: f", e.g. {sorted(ids)[:3]}" if show_ids else ""
    if absent:
        raise PreflightError(f"{len(absent)} of {len(wanted)} images are not in the given folders{example(absent)}. "
                             "The dataset has two image folders: give both, or their parent")
    if clash:
        raise PreflightError(f"{len(clash)} images exist twice with different sizes{example(clash)}")
    empty = [i for i, path in found.items() if path.stat().st_size == 0]
    if empty:
        raise PreflightError(f"{len(empty)} image files are empty{example(empty)}")
    return found


def load_context(metadata: Path, wanted: set[str]) -> dict[str, dict]:
    """Age, sex and body site per image. The diagnosis column is never kept, nor any row of another split."""
    with open(metadata, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        lacking = [c for c in ("image_id", *CONTEXT) if c not in (reader.fieldnames or [])]
        if lacking:
            raise PreflightError(f"{metadata.name} lacks a column this run needs: {lacking}")
        kept = [{c: r[c] for c in ("image_id", *CONTEXT)} for r in reader if r["image_id"] in wanted]
    meta = pd.DataFrame(kept, columns=["image_id", *CONTEXT]).replace("", np.nan)
    meta["age"] = pd.to_numeric(meta["age"])
    meta = meta.drop_duplicates()
    if meta["image_id"].duplicated().any():
        raise PreflightError(f"{metadata.name} gives different values for the same image")
    if len(meta) != len(wanted):
        raise PreflightError(f"{metadata.name} has no row for {len(wanted) - len(meta)} of {len(wanted)} images")
    return meta.set_index("image_id").to_dict("index")


def probe_picture() -> bytes:
    """A generated picture (no patient image) that exercises decode, CNN, gate, heatmap and rules."""
    yy, xx = np.mgrid[0:450, 0:600]
    noise = np.random.default_rng(0).normal(0, 20, (450, 600, 3))
    skin = np.stack([200 - xx / 10, 150 - yy / 10, 130 + 0 * xx], axis=-1) + noise
    buf = io.BytesIO()
    Image.fromarray(np.clip(skin, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def check_live_path(predictor, engine, decode) -> None:
    """The whole path must work, with the gate and a heatmap, before a run is claimed."""
    row = predict_one("probe", lambda _: probe_picture(), decode, predictor, engine, {}, retries=0)
    if row["status"] not in ("assessed", "cannot_assess"):
        raise PreflightError(f"the live path failed on a generated picture: {row['error']}")
    c1 = predictor.c1(probe_picture())
    if not valid_probs(c1):
        raise PreflightError("the model gave invalid probabilities on a generated picture")
    if c1.get("ood_score") is None:
        raise PreflightError("the out-of-scope gate is not active: C1 has no ood_score")


def check_output(out: Path, split: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    left = [p.name for p in out.glob(f"{split}_outcomes*")]
    if left:
        raise PreflightError(f"{out} already holds {', '.join(sorted(left))}: results are never overwritten")
    probe = out / ".write_check"
    probe.write_text("ok")
    probe.unlink()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--manifest", type=Path, default=None, help="freeze manifest (test: always results/test_run/)")
    ap.add_argument("--spec", type=Path, required=True, help="frozen model spec (weights/*.json)")
    ap.add_argument("--rules", type=Path, default=ACTIVE_RULES, help="frozen rule file (default: the active rules)")
    ap.add_argument("--definition", type=Path, default=O2_DEFINITION, help="frozen O2 definition")
    ap.add_argument("--mel-threshold", type=float, required=True, help="frozen O1 operating point (checked only)")
    ap.add_argument("--images", type=Path, nargs="+", required=True, help="folder(s) holding <image_id>.jpg")
    ap.add_argument("--metadata", type=Path, required=True, help="HAM10000 metadata CSV (age, sex, localization)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--confirm", default=None, help="test split only: the confirmation phrase")
    a = ap.parse_args(argv)
    test = a.split == "test"

    if test and a.out.resolve() != TEST_RUN.resolve():
        raise SystemExit(f"test outputs go to {TEST_RUN} only")
    if not test and a.out.resolve() == TEST_RUN.resolve():
        raise SystemExit("validation outputs must not be written to the test-run folder")
    if test:
        check_test_authorised(a.confirm)  # the seal comes first, before anything else is read
        if a.manifest is not None and a.manifest.resolve() != MANIFEST.resolve():
            raise SystemExit(f"the test split uses {MANIFEST} only")
        a.manifest = MANIFEST
        if (a.out / "predict.STARTED").exists():
            claim_run(a.out, "predict")  # raises: the run has been used
    if a.manifest is None:
        raise SystemExit("--manifest is required: write one with python -m evaluation.freeze")

    # 2-3: frozen files, then the model, gate and rules
    frozen = verify(a.manifest, spec=a.spec, rules=a.rules, definition=a.definition, metadata=a.metadata,
                    mel_threshold=a.mel_threshold)
    from perception.ensemble import EnsemblePredictor, load_spec  # torch is only needed for a real run
    from perception.imageio import decode_rgb

    predictor, engine = EnsemblePredictor(load_spec(a.spec)), TriageEngine(a.rules)
    check_live_path(predictor, engine, decode_rgb)

    # 4-5: the images, their context and the output folder
    rows = split_rows(a.split, confirm=a.confirm)
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise PreflightError("the split file lists an image twice")
    files = find_images(a.images, set(ids), show_ids=not test)
    context = load_context(a.metadata, set(ids))
    check_output(a.out, a.split)
    print(f"preflight passed: {len(ids)} images, {frozen['settings']['model_version']}, "
          f"rules {engine.version}, manifest {sha256_file(a.manifest)[:12]}", flush=True)

    if test:
        claim_run(a.out, "predict")  # from here on the one permitted run is used
    partial = a.out / f"{a.split}_outcomes.partial.csv"
    df = run(ids, lambda i: files[i].read_bytes(), decode_rgb, predictor, engine, context.__getitem__, partial)
    csv_path = a.out / f"{a.split}_outcomes.csv"
    df.to_csv(csv_path, index=False)
    partial.unlink()
    by_status = {str(k): int(v) for k, v in df["status"].value_counts().items()}
    failures = sum(by_status.get(s, 0) for s in FAILED)
    (a.out / f"{a.split}_predict_run.json").write_text(json.dumps({
        "split": a.split, "finished": True, "images": len(df), "expected_images": len(ids), "by_status": by_status,
        "failures": failures, "spec": a.spec.name, "rules_version": engine.version,
        "manifest_sha256": sha256_file(a.manifest), "outcomes_sha256": sha256_file(csv_path)}, indent=2),
        encoding="utf-8")
    print(df["status"].value_counts().to_string())
    if failures:
        print(f"NOT CLEAN: {failures} of {len(df)} images failed. They are kept and count as failures.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
