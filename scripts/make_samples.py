"""Draw the sample inputs described in samples/README.md. No patient image is used.

    python -m scripts.make_samples [--out samples]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def lesion(seed: int = 7) -> Image.Image:
    """An uneven dark spot on a skin-coloured background."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:450, 0:600]
    angle = np.arctan2(y - 225, x - 300)
    edge = 95 + 14 * np.sin(3 * angle) + 9 * np.cos(5 * angle)
    inside = 1 / (1 + np.exp((np.hypot(x - 300, y - 225) - edge) / 6))
    skin, spot = np.array([222, 178, 160.0]), np.array([112, 68, 52.0])
    rgb = skin + inside[..., None] * (spot - skin) + rng.normal(0, 7, (450, 600, 3))
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def landscape(seed: int = 3) -> Image.Image:
    rng = np.random.default_rng(seed)
    rgb = np.zeros((450, 600, 3))
    rgb[:] = (70, 130, 210)
    rgb[300:] = (60, 150, 60)
    rgb[200:320, 380:500] = (190, 60, 50)
    return Image.fromarray(np.clip(rgb + rng.normal(0, 10, rgb.shape), 0, 255).astype(np.uint8))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("samples"))
    out = ap.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    lesion().save(out / "drawn-lesion.png")
    lesion().filter(ImageFilter.GaussianBlur(8)).save(out / "drawn-lesion-blurred.png")
    landscape().save(out / "not-a-lesion.png")
    (out / "not-an-image.png").write_text("This is a text file with the name of an image.\n")
    print(f"wrote 4 files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
