"""Which perception the API uses (DERM-17).

- Real CNN: set DERMASCAN_CHECKPOINT to a best.pt written by perception/train.py. Needs PyTorch
  (requirements.txt). The model is loaded once, at start-up.
- Mock (default): app/mock_perception.py, so CI and the review screen run without PyTorch.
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


def default_perception() -> Perception:
    checkpoint = os.environ.get("DERMASCAN_CHECKPOINT")
    if checkpoint:
        return CnnPerception(checkpoint, device=os.environ.get("DERMASCAN_DEVICE"))
    return MockPerception()
