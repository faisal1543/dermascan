"""DERM-17: the API uses the mock unless a checkpoint is configured, and any C1 source plugs in."""
import hashlib

from app.config import MOCK_MODEL_VERSION
from app.perception import MockPerception, default_perception
from app.service import AssessmentService
from tests.test_app_core import image_bytes


class FixedPerception:
    model_version = "cnn-test-v1"

    def c1(self, image, image_sha256):
        probs = {"akiec": 0.01, "bcc": 0.01, "bkl": 0.02, "df": 0.01, "mel": 0.85, "nv": 0.09, "vasc": 0.01}
        return {"image_id": f"sha256:{image_sha256}", "probs": probs, "p_malignant": 0.87, "entropy": 0.3,
                "in_distribution": True, "ood_score": None, "heatmap_png_b64": None,
                "model_version": self.model_version}


def test_default_is_mock_without_checkpoint(monkeypatch):
    monkeypatch.delenv("DERMASCAN_CHECKPOINT", raising=False)
    assert isinstance(default_perception(), MockPerception)
    assert AssessmentService().model_version == MOCK_MODEL_VERSION


def test_service_uses_injected_perception():
    service = AssessmentService(perception=FixedPerception())
    assert service.model_version == "cnn-test-v1"
    out = service.assess(image_bytes(), age=70, site="back", clinician="dr-a")
    assert out["c1"]["model_version"] == "cnn-test-v1"
    assert out["c1"]["image_id"] == "sha256:" + hashlib.sha256(image_bytes()).hexdigest()
    assert out["c2"]["urgency"] == "urgent"  # strong melanoma evidence



def test_thread_setting_is_validated(monkeypatch):
    import pytest as _pytest

    from app.perception import cpu_threads
    monkeypatch.delenv("DERMASCAN_THREADS", raising=False)
    assert cpu_threads() is None
    monkeypatch.setenv("DERMASCAN_THREADS", "6")
    assert cpu_threads() == 6
    for bad in ("0", "-2", "six"):
        monkeypatch.setenv("DERMASCAN_THREADS", bad)
        with _pytest.raises(ValueError):
            cpu_threads()
