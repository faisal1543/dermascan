"""Why do saved and live validation results differ for one image? Validation only (protocol, open point 6).

    python -m evaluation.precision_check --images <image folder 1> <image folder 2> --metadata <HAM10000_metadata.csv>

The saved predictions (perception.evaluate_runs) were made on a graphics card with mixed precision (torch.autocast), 32
images at a time. The served path (perception.inference) uses full precision on a processor, one image at a time. This
runs the same weights each way and compares probabilities and recommendations, changing one factor at a time.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.guard import ROOT, split_rows
from perception.imageio import decode_rgb
from perception.inference import eval_transform, load_for_inference
from perception.labels import CLASSES
from reasoning.fuzzy import MALIGNANT, TriageEngine

SPEC = json.loads((ROOT / "weights" / "single-resnet18-baseline-none.json").read_text())
SAVED = ROOT / "results" / "derm53_calibration" / "val_predictions_resnet18-baseline-none.csv"


def probabilities(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) / SPEC["members"][0]["temperature"]
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@torch.no_grad()
def logits(model, tensors, device: str, mixed: bool, batch: int) -> np.ndarray:
    model = model.to(device).eval()
    out = []
    for i in range(0, len(tensors), batch):
        x = torch.stack(tensors[i:i + batch]).to(device)
        with torch.autocast(device_type="cuda", enabled=mixed):
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=Path, nargs="+", required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    a = ap.parse_args(argv)
    ids = sorted(r["image_id"] for r in split_rows("val"))  # validation rows only; the guard refuses the test split
    keep = set(ids)
    meta = {r["image_id"]: r for r in csv.DictReader(open(a.metadata)) if r["image_id"] in keep}
    saved = {r["image_id"]: r for r in csv.DictReader(open(SAVED))}
    assert set(saved) == keep and len(ids) == 1503
    files = {i: next(d / f"{i}.jpg" for d in a.images if (d / f"{i}.jpg").exists()) for i in ids}
    t, plain, served = eval_transform(224), [], []
    for i in ids:
        with Image.open(files[i]) as img:
            plain.append(t(img.convert("RGB")))          # as evaluate_runs reads it
        served.append(t(decode_rgb(files[i].read_bytes())))  # as the server reads it
    res = {"images": len(ids), "python": platform.python_version(), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "input_tensors_identical": bool(all(torch.equal(x, y) for x, y in zip(plain, served)))}
    model = load_for_inference(ROOT / "weights" / SPEC["members"][0]["checkpoint"], device="cpu").model
    runs = {"saved file": np.array([[float(saved[i][f"p_{c}"]) for c in CLASSES] for i in ids])}
    if torch.cuda.is_available():
        runs["graphics card, mixed precision, 32 at a time"] = probabilities(logits(model, plain, "cuda", True, 32))
        runs["graphics card, mixed precision, repeated"] = probabilities(logits(model, plain, "cuda", True, 32))
        runs["graphics card, full precision, 32 at a time"] = probabilities(logits(model, plain, "cuda", False, 32))
    runs["processor, full precision, 32 at a time"] = probabilities(logits(model, served, "cpu", False, 32))
    runs["processor, full precision, one at a time"] = probabilities(logits(model, served, "cpu", False, 1))
    engine = TriageEngine()

    def recommend(p):
        out = []
        for i, q in zip(ids, p):
            c = {f"p_{k}": float(v) for k, v in zip(CLASSES, q)}
            c["p_malignant"] = sum(c[f"p_{k}"] for k in MALIGNANT)
            c["entropy"] = float(-(np.clip(q, 1e-12, 1) * np.log(np.clip(q, 1e-12, 1))).sum() / np.log(7))
            age = meta[i]["age"]
            out.append(engine.assess(c, age=float(age) if age else None, site=meta[i]["localization"])["urgency"])
        return out

    base, want = runs["processor, full precision, one at a time"], recommend(runs["processor, full precision, one at a time"])
    k = ids.index("ISIC_0033481")
    res["runs"] = {}
    for name, p in runs.items():
        rec = recommend(p)
        res["runs"][name] = {"max_difference_to_served": float(np.abs(p - base).max()),
                             "max_difference_to_saved": float(np.abs(p - runs["saved file"]).max()),
                             "other_recommendation_than_served": [i for i, x, y in zip(ids, rec, want) if x != y],
                             "ISIC_0033481": {"p_mel": round(float(p[k][CLASSES.index("mel")]), 6), "level": rec[k]}}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
