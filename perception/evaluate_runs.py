"""DERM-26: validation logits with test-time augmentation (TTA) and a CPU latency estimate, per checkpoint.

    python -m perception.evaluate_runs --images /kaggle/input --checkpoint NAME=path/to/best.pt [...] --out runs/eval

For each checkpoint writes <NAME>.npz with:
  logits_none       raw logits (one forward pass)
  logits_flip4      log of the mean softmax over identity, h-flip, v-flip, both
  logits_dihedral8  log of the mean softmax over the 8 rotations/reflections of the square crop
  label, image_id, lesion_id   validation rows in splits.csv order
  cpu_forward_s     median single-image forward time on CPU (4 threads)
  cpu_overhead_s    median extra time for a full live C1 (decode, transform, Grad-CAM) beyond one forward
Lesions have no fixed orientation in dermoscopy, so rotations and reflections are label-preserving.
Validation only (Ground rule 2): the split file is read, rows of the other splits are dropped, and no test image is opened.
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from perception.inference import Predictor, build_model, eval_transform
from perception.labels import CLASS_TO_INDEX, CLASSES
from perception.train import index_images


class ValSet(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.paths[i]) as img:
            return self.transform(img.convert("RGB"))


def views(x: torch.Tensor, mode: str):
    if mode == "none":
        return [x]
    flips = [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]
    if mode == "flip4":
        return flips
    rots = [torch.rot90(x, k, dims=(-2, -1)) for k in range(4)]
    return rots + [r.flip(-1) for r in rots]  # dihedral8


@torch.no_grad()
def tta_logits(model, loader, device) -> dict[str, np.ndarray]:
    model.eval()
    out = {m: [] for m in ("none", "flip4", "dihedral8")}
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            per_view = [model(v).float() for v in views(x, "dihedral8")]
        out["none"].append(per_view[0].cpu().numpy())
        probs = [torch.softmax(z, dim=1) for z in per_view]
        flip_idx = [0, 4, 6, 2]  # identity, h-flip, v-flip (= rot180 + h-flip), both (= rot180)
        out["flip4"].append(torch.log(torch.stack([probs[i] for i in flip_idx]).mean(0).clamp_min(1e-12)).cpu().numpy())
        out["dihedral8"].append(torch.log(torch.stack(probs).mean(0).clamp_min(1e-12)).cpu().numpy())
    return {m: np.concatenate(v) for m, v in out.items()}


def cpu_latency(model_cpu: torch.nn.Module, size: int, sample_bytes: list[bytes], version: str) -> tuple[float, float]:
    torch.set_num_threads(4)
    model_cpu.eval()
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        for _ in range(3):
            model_cpu(x)
        fwd = []
        for _ in range(10):
            t0 = time.perf_counter()
            model_cpu(x)
            fwd.append(time.perf_counter() - t0)
    predictor = Predictor(model_cpu, version, size=size, device="cpu")
    full = []
    for b in sample_bytes:
        t0 = time.perf_counter()
        predictor.c1(b)
        full.append(time.perf_counter() - t0)
    f, c = statistics.median(fwd), statistics.median(full)
    return f, max(c - f, 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("splits/splits.csv"))
    ap.add_argument("--checkpoint", action="append", required=True, help="NAME=path/to/best.pt")
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = pd.read_csv(args.splits)
    val = val[val.split == "val"].reset_index(drop=True)  # Ground rule 2
    index = index_images(args.images)
    paths = [index[i] for i in val.image_id]
    labels = val.dx.map(CLASS_TO_INDEX).to_numpy()
    sample_bytes = [Path(p).read_bytes() for p in paths[:10]]

    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if list(ckpt.get("classes", CLASSES)) != CLASSES:
            raise ValueError(f"{name}: class order differs (Ground rule 4)")
        backbone, size = ckpt.get("backbone", "resnet18"), int(ckpt.get("args", {}).get("size", 224))
        model = build_model(backbone, float(ckpt.get("args", {}).get("dropout", 0.0)), pretrained=False)
        model.load_state_dict(ckpt["model"])
        loader = DataLoader(ValSet(paths, eval_transform(size)), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
        t0 = time.time()
        logits = tta_logits(model.to(device), loader, device)
        gpu_s = time.time() - t0
        fwd, overhead = cpu_latency(model.cpu(), size, sample_bytes, ckpt.get("model_version", name))
        np.savez(args.out / f"{name}.npz", logits_none=logits["none"], logits_flip4=logits["flip4"],
                 logits_dihedral8=logits["dihedral8"], label=labels, image_id=val.image_id.to_numpy().astype(str),
                 lesion_id=val.lesion_id.to_numpy().astype(str), cpu_forward_s=fwd, cpu_overhead_s=overhead,
                 size=size, backbone=backbone)
        acc = (logits["none"].argmax(1) == labels).mean()
        print(f"{name}: {backbone} @{size}px | GPU eval {gpu_s:.0f}s | argmax acc {acc:.3f} | "
              f"CPU forward {fwd:.3f}s + overhead {overhead:.3f}s", flush=True)


if __name__ == "__main__":
    main()
