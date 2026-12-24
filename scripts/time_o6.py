"""O6 / QR1 latency measurement through the API, on the demo laptop's CPU (R13, DERM-51).

The criterion (design report QR1): the 95th percentile is under 3 s per case over 50 validation images, measured
on the demo laptop's CPU. One case is a full POST /api/assess: upload, decode, out-of-scope check, CNN with
temperature, Grad-CAM, fuzzy layer and the case-log write. The request goes through the real FastAPI app
in-process (TestClient), so no network time is added. The served model is loaded from the spec, exactly as
`uvicorn app.main:app` loads it.

    set DERMASCAN_ENSEMBLE=weights\\single-resnet18-baseline-none.json     (Windows; `export` on macOS/Linux)
    python scripts/time_o6.py --images <folder with the HAM10000 .jpg files> --out results/o6/demo-laptop.json

- Images: the 50 validation images listed in results/o6/o6_images.txt (fixed with seed 42; validation only).
- Warm-up: 3 requests are timed separately and reported, then left out of the 50.
- Cold start (app creation and model load) is reported separately.
- Refuses to time mock perception, so a measurement without the model cannot be mistaken for a real one.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMAGE_LIST = ROOT / "results" / "o6" / "o6_images.txt"
N_IMAGES, N_WARMUP, LIMIT_S, SEED = 50, 3, 3.0, 42


def choose_images(splits: Path = ROOT / "splits" / "splits.csv", n: int = N_IMAGES, seed: int = SEED) -> list[str]:
    """n validation image ids, fixed by seed (rows of other splits are dropped while reading)."""
    with open(splits, newline="") as f:
        val = sorted(r["image_id"] for r in csv.DictReader(f) if r["split"] == "val")
    return sorted(random.Random(seed).sample(val, n))


def nearest_rank(values: list[float], q: float) -> float:
    """Nearest-rank percentile (no interpolation): the smallest value with at least q% of values at or below it."""
    s = sorted(values)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def summary(seconds: list[float]) -> dict:
    return {"n": len(seconds), "median_s": round(statistics.median(seconds), 3),
            "p90_s": round(nearest_rank(seconds, 90), 3), "p95_s": round(nearest_rank(seconds, 95), 3),
            "max_s": round(max(seconds), 3), "mean_s": round(statistics.fmean(seconds), 3)}


def machine() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version()}
    try:
        import torch
        info |= {"torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                 "cuda_available": torch.cuda.is_available()}
    except ImportError:
        info["torch"] = None
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                            text=True, check=True).stdout.strip()
    except Exception:
        info["git_commit"] = None
    return info


def time_requests(client, images: list[bytes], need_gate: bool = True) -> list[float]:
    out = []
    for data in images:
        t0 = time.perf_counter()
        r = client.post("/api/assess", files={"image": ("case.jpg", data, "image/jpeg")},
                        data={"clinician": "o6-timing"})
        out.append(time.perf_counter() - t0)
        if r.status_code != 200:
            raise RuntimeError(f"request failed: {r.status_code} {r.text[:200]}")
        if need_gate and r.json()["c1"].get("ood_score") is None:
            raise SystemExit("the out-of-scope gate is not active: O6 is timed with the gate on (docs/o6-timing.md)")
    return out


def run(images: list[bytes], allow_mock: bool = False) -> dict:
    from fastapi.testclient import TestClient

    from app.caselog import CaseLog
    from app.config import MOCK_MODEL_VERSION
    from app.main import create_app
    from app.service import AssessmentService

    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        service = AssessmentService(caselog=CaseLog(Path(tmp) / "o6.db"))
        client = TestClient(create_app(service))
        cold = time.perf_counter() - t0
        version = client.get("/health").json().get("model_version")
        if version == MOCK_MODEL_VERSION and not allow_mock:
            raise SystemExit("perception is mocked: set DERMASCAN_ENSEMBLE to the served model's spec first")
        warm = time_requests(client, images[:N_WARMUP], need_gate=not allow_mock)
        timed = time_requests(client, images, need_gate=not allow_mock)
    s = summary(timed)
    return {"model_version": version, "cold_start_s": round(cold, 3), "warmup_s": [round(x, 3) for x in warm],
            "gate_active": not allow_mock, "per_case": s, "criterion": f"p95 < {LIMIT_S} s over {len(images)} validation images",
            "meets_criterion": s["p95_s"] < LIMIT_S and len(images) == N_IMAGES and not allow_mock,
            "seconds": [round(x, 4) for x in timed]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=Path, nargs="+", required=True,
                    help="folder(s) holding <image_id>.jpg; the Kaggle dataset has two, give both or their parent")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--note", default="", help="e.g. 'plugged in, Windows best performance, other apps closed'")
    a = ap.parse_args(argv)
    ids = IMAGE_LIST.read_text().split()
    if len(ids) != N_IMAGES:
        raise SystemExit(f"{IMAGE_LIST} must list {N_IMAGES} images")
    found = {p.stem: p for folder in a.images for p in folder.rglob("*.jpg") if p.stem in set(ids)}
    if len(found) != N_IMAGES:
        raise SystemExit(f"found {len(found)} of the {N_IMAGES} listed images in the given folder(s)")
    images = [found[i].read_bytes() for i in ids]
    res = run(images)
    spec = os.environ.get("DERMASCAN_ENSEMBLE")
    res |= {"machine": machine(), "note": a.note, "spec": spec,
            "spec_sha256": hashlib.sha256(Path(spec).read_bytes()).hexdigest() if spec else None,
            "images_list_sha256": hashlib.sha256(IMAGE_LIST.read_bytes()).hexdigest()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "seconds"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
