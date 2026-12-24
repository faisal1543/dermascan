"""DERM-28: fit the out-of-scope check for the served model and set its thresholds (run on Kaggle).

    python -m perception.fit_ood --spec weights/single-convnext-small-288-none.json \
        --images /kaggle/input/ham10000 --ood-images /kaggle/input/caltech-101 \
        --out weights/ood-convnext-small-288.npz --report results/derm28_ood

Pre-registered rule (written 18 Dec 2026, before any run):
 1. Features: global average of the last feature map of the spec's Grad-CAM member (the same vector
    perception.inference.pooled() gives live), with the evaluation transform, no TTA.
 2. Mahalanobis: class means + tied covariance (shrinkage 0.01) fitted on TRAIN images only.
 3. Distance threshold: the 99th percentile of VALIDATION distances, so at most 1% of real
    validation images are refused as out of scope.
 4. Sharpness threshold: the 1st percentile of VALIDATION sharpness (perception/ood.py), so at most
    1% are refused as blurry. Together at most 2% of in-scope images get "cannot assess".
 5. Reported, not tuned: detection rate on the non-dermoscopic photos (Caltech 101, CC BY 4.0; see
    data/README.md), on a blurred copy of 200 validation images, and the distance AUROC.
No test image is opened (Ground rule 2): the split file is read and only train and validation rows are kept.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import ImageFilter

from perception.ensemble import load_spec
from perception.imageio import decode_rgb
from perception.inference import load_for_inference, pooled
from perception.labels import CLASS_TO_INDEX
from perception.ood import Mahalanobis, OodGate, auroc, lower_threshold, sharpness, upper_threshold
from perception.train import index_images

KEEP = 0.99


@torch.no_grad()
def features(pred, paths, blur: float = 0.0, batch: int = 32):
    feats, sharp = [], []
    for i in range(0, len(paths), batch):
        imgs = []
        for p in paths[i:i + batch]:
            rgb = decode_rgb(Path(p).read_bytes())  # same decoding as the live path (EXIF applied)
            if blur:
                rgb = rgb.filter(ImageFilter.GaussianBlur(blur))
            sharp.append(sharpness(rgb))
            imgs.append(pred.transform(rgb))
        x = torch.stack(imgs).to(pred.device)
        feats.append(pooled(pred._features(x)))
    return np.concatenate(feats), np.array(sharp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True, help="HAM10000 images (any folder layout)")
    ap.add_argument("--ood-images", type=Path, required=True, help="folder of non-dermoscopic photos")
    ap.add_argument("--splits", type=Path, default=Path("splits/splits.csv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=Path("results/derm28_ood"))
    ap.add_argument("--max-ood", type=int, default=1000)
    args = ap.parse_args(argv)

    spec = load_spec(args.spec, gate=False)
    member = next(m for m in spec["members"] if m["name"] == spec["gradcam_member"])
    pred = load_for_inference(member["checkpoint"], device="cuda" if torch.cuda.is_available() else "cpu")
    pred.model.eval()

    splits = pd.read_csv(args.splits)
    splits = splits[splits.split.isin(["train", "val"])]  # Ground rule 2: never test
    index = index_images(args.images)
    tr, va = splits[splits.split == "train"], splits[splits.split == "val"]
    f_tr, _ = features(pred, [index[i] for i in tr.image_id])
    f_va, s_va = features(pred, [index[i] for i in va.image_id])
    maha = Mahalanobis.fit(f_tr, tr.dx.map(CLASS_TO_INDEX).to_numpy())
    d_va = maha.score(f_va)
    gate = OodGate(maha, upper_threshold(d_va, KEEP), lower_threshold(s_va, KEEP),
                   {"member": member["name"], "model_version": spec["model_version"], "keep": KEEP,
                    "fitted_on": "train features; thresholds on validation", "date": time.strftime("%Y-%m-%d")})

    ood_paths = sorted(p for p in args.ood_images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    ood_paths = [ood_paths[i] for i in np.random.default_rng(42).permutation(len(ood_paths))[:args.max_ood]]
    f_ood, s_ood = features(pred, ood_paths)
    d_ood = maha.score(f_ood)
    f_bl, s_bl = features(pred, [index[i] for i in va.image_id[:200]], blur=4.0)

    def refused(d, s):
        return float(np.mean((s < gate.min_sharpness) | (d > gate.threshold)))

    report = {"n_train": len(tr), "n_val": len(va), "n_ood_photos": len(ood_paths),
              "distance_threshold": gate.threshold, "min_sharpness": gate.min_sharpness,
              "val_refused": refused(d_va, s_va),
              "ood_photos_refused": refused(d_ood, s_ood),
              "blurred_val_refused": refused(maha.score(f_bl), s_bl),
              "distance_auroc_val_vs_ood": auroc(d_va, d_ood)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gate.save(args.out)
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
