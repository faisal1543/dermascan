"""Which perception the API uses (DERM-17).

- Real CNN: set DERMASCAN_CHECKPOINT to a best.pt written by perception/train.py. Needs PyTorch
  (requirements.txt). The model is loaded once, at start-up.
- Ensemble (DERM-28): set DERMASCAN_ENSEMBLE to a spec JSON from perception/ensemble.py. Takes
  precedence over DERMASCAN_CHECKPOINT.
- Mock (default): app/mock_perception.py, so CI and the review screen run without PyTorch.

Set DERMASCAN_REQUIRE_MODEL=1 for a demo, a study session or a release: the server then refuses to start with made-up
results. With DERMASCAN_ENSEMBLE or DERMASCAN_CHECKPOINT set, a model that cannot load always stops the server; it never
falls back to the mock.
"""
from __future__ import annotations

import os
from typing import Protocol

from app.config import MOCK_MODEL_VERSION
from app.mock_perception import mock_c1


class Perception(Protocol):
    model_version: str

    def c1(self, image: bytes, image_sha256: str) -> dict: ...


class MockPerception:
    model_version = MOCK_MODEL_VERSION

    def c1(self, image: bytes, image_sha256: str) -> dict:
        return mock_c1(image_sha256)


class CnnPerception:
    def __init__(self, checkpoint: str, device: str | None = None):
        from perception.inference import load_for_inference  # imports PyTorch only when used

        self.predictor = load_for_inference(checkpoint, device=device)
        self.model_version = self.predictor.model_version

    def c1(self, image: bytes, image_sha256: str) -> dict:
        return self.predictor.c1(image, image_sha256)


class EnsemblePerception:
    def __init__(self, spec_path: str, device: str | None = None):
        from perception.ensemble import EnsemblePredictor, load_spec  # imports PyTorch only when used

        self.predictor = EnsemblePredictor(load_spec(spec_path), device=device)
        self.model_version = self.predictor.model_version

    def c1(self, image: bytes, image_sha256: str) -> dict:
        return self.predictor.c1(image, image_sha256)


def cpu_threads() -> int | None:
    """DERMASCAN_THREADS: PyTorch CPU threads for the model (R13). The demo laptop is fastest at 6
    (results/derm28_timing/). Unset: PyTorch's default. A value that is not a positive integer stops start-up."""
    raw = os.environ.get("DERMASCAN_THREADS")
    if raw is None or raw.strip() == "":
        return None
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"DERMASCAN_THREADS must be a positive integer, got {raw!r}")
    return n


def apply_threads() -> None:
    n = cpu_threads()
    if n is not None:
        import torch  # only when a real model is loaded

        torch.set_num_threads(n)


def default_perception() -> Perception:
    if os.environ.get("DERMASCAN_ENSEMBLE") or os.environ.get("DERMASCAN_CHECKPOINT"):
        apply_threads()
    spec = os.environ.get("DERMASCAN_ENSEMBLE")
    if spec:
        return EnsemblePerception(spec, device=os.environ.get("DERMASCAN_DEVICE"))
    checkpoint = os.environ.get("DERMASCAN_CHECKPOINT")
    if checkpoint:
        return CnnPerception(checkpoint, device=os.environ.get("DERMASCAN_DEVICE"))
    if os.environ.get("DERMASCAN_REQUIRE_MODEL", "").strip() not in ("", "0"):
        raise RuntimeError("DERMASCAN_REQUIRE_MODEL is set but no model is configured: set DERMASCAN_ENSEMBLE to "
                           "weights/single-resnet18-baseline-none.json (README, 'Run the real system')")
    return MockPerception()
