"""DERM-28 / O6: time the live C1 on this machine's CPU (objective O6: under 3 s per case).

Times exactly what the API runs for one image: decode, per-member transform, the TTA views through each member,
the ensemble maths and the Grad-CAM heatmap (perception.ensemble.EnsemblePredictor.c1). The reasoning layer
adds well under a millisecond and is left out.

    python scripts/time_ensemble.py --spec weights/ensemble-top3.json --spec weights/ensemble-all.json \
        --runs 20 --out results/derm28_timing/<machine>.json

With no --images, a 600 x 450 JPEG of noise is used (the size of a HAM10000 image); decoding it costs about
the same as a real one. Pass --images DIR to time on real JPEG/PNG files instead.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sample_images(folder: Path | None, n: int) -> list[bytes]:
    if folder:
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:n]
        if not files:
            raise SystemExit(f"no JPEG or PNG files in {folder}")
        return [p.read_bytes() for p in files]
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    out = []
    for _ in range(min(n, 5)):
        arr = rng.integers(0, 256, (450, 600, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, "JPEG", quality=90)
        out.append(buf.getvalue())
    return out


def cpu_name() -> str:
    if platform.system() == "Windows":
        return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def time_spec(spec_path: Path, images: list[bytes], runs: int, warmup: int, device: str = "cpu") -> dict:
    import torch

    from perception.ensemble import EnsemblePredictor, load_spec

    spec = load_spec(spec_path)
    t0 = time.perf_counter()
    pred = EnsemblePredictor(spec, device=device)
    load_s = time.perf_counter() - t0
    for i in range(warmup):
        pred.c1(images[i % len(images)])
    times = []
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    for i in range(runs):
        sync()
        t = time.perf_counter()
        c1 = pred.c1(images[i % len(images)])
        sync()
        times.append(time.perf_counter() - t)
    assert abs(sum(c1["probs"].values()) - 1) < 1e-3 and c1["heatmap_png_b64"]
    times.sort()
    return {"spec": str(spec_path), "model_version": spec["model_version"],
            "members": [m["name"] for m in spec["members"]], "tta": spec["tta"],
            "load_seconds": round(load_s, 2), "runs": runs, "warmup": warmup,
            "median_s": round(statistics.median(times), 3),
            "p90_s": round(times[int(0.9 * (len(times) - 1))], 3),
            "max_s": round(times[-1], 3), "under_3s": statistics.median(times) < 3.0,
            "torch_threads": torch.get_num_threads(), "device": device}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Time the live ensemble C1 on CPU (O6)")
    ap.add_argument("--spec", type=Path, action="append", required=True)
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: PyTorch's choice)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                    help="cpu for O6 as written; cuda (NVIDIA laptop) or mps (Apple silicon) for comparison")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    images = sample_images(args.images, max(args.runs, 5))
    if args.device == "cuda":
        gpu = torch.cuda.get_device_name(0)
    elif args.device == "mps":
        gpu = "Apple GPU (MPS)"
    else:
        gpu = None
    result = {"machine": platform.node(), "gpu": gpu, "os": f"{platform.system()} {platform.release()}", "cpu": cpu_name(),
              "logical_cpus": os.cpu_count(), "python": platform.python_version(), "torch": torch.__version__,
              "images": str(args.images) if args.images else "synthetic 600x450 JPEG",
              "date": time.strftime("%Y-%m-%d %H:%M"), "results": []}
    for spec in args.spec:
        r = time_spec(spec, images, args.runs, args.warmup, args.device)
        result["results"].append(r)
        print(f"{r['model_version']}: median {r['median_s']} s, p90 {r['p90_s']} s "
              f"({'meets' if r['under_3s'] else 'misses'} 3 s), {args.device}, {r['torch_threads']} threads", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
