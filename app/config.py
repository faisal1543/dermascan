"""Settings shared by the API (DERM-13). Values come from docs/contracts.md, contract C3."""
from __future__ import annotations

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB (C3)
# The whole multipart body: the image plus the short text fields and part headers. A longer request is
# refused while it is still arriving (app/limits.py), so it is never collected in full.
MAX_BODY_BYTES = MAX_IMAGE_BYTES + 64 * 1024
MAX_IMAGE_PIXELS = 50_000_000  # checked from the header, before decoding (about 150 MB once decoded)
IMAGE_DECODERS = ("JPEG", "PNG")  # the only Pillow decoders an upload can reach
ALLOWED_FORMATS = {"JPEG", "PNG", "MPO"}  # checked on the decoded image, not the file name.
# MPO is the multi-picture JPEG some phone cameras save; Pillow decodes its first frame like a JPEG.
MAX_REASON_CHARS = 500  # the same limit as the reason box on the screen

# The 15 HAM10000 body sites (C3). A missing value means "unknown".
SITES = (
    "abdomen", "acral", "back", "chest", "ear", "face", "foot", "genital", "hand",
    "lower extremity", "neck", "scalp", "trunk", "upper extremity", "unknown",
)

DECISIONS = ("urgent", "routine", "monitor")

NOTICE = "Decision support only, not a diagnosis."

# Mock perception (app/mock_perception.py) is used unless DERMASCAN_CHECKPOINT is set (app/perception.py).
MOCK_MODEL_VERSION = "mock-cnn-v0"
