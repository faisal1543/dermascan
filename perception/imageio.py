"""Decode an uploaded image the same way everywhere in perception (DERM-28).

Phone cameras often store the picture sideways and record the turn in an EXIF tag. Without
exif_transpose the CNN, the Grad-CAM overlay and the sharpness check would all see a rotated image.
"""
from __future__ import annotations

import io

from PIL import Image, ImageOps


def decode_rgb(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as img:
        return ImageOps.exif_transpose(img).convert("RGB")
