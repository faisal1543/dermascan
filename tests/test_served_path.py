"""Audit findings N4, N12 and N18: the configuration that is really served, from start-up to a refused image.

The shipped spec (weights/single-resnet18-baseline-none.json) is used as it is. Only its two private files are
replaced, by a randomly initialised ResNet-18 and a gate fitted on generated pictures, with matching hashes. The app
is started the documented way, through DERMASCAN_ENSEMBLE. So these tests fail if the gate, the temperature or the
real model drops out of the live path. They say nothing about the real model's accuracy.

The first group needs no PyTorch. The rest runs in the `torch-cpu` CI job, where DERMASCAN_CI_TORCH=1 turns a missing
PyTorch into a failure instead of a skip.
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from perception.ensemble import load_spec

ROOT = Path(__file__).resolve().parents[1]
SERVED = ROOT / "weights" / "single-resnet18-baseline-none.json"


# --- the shipped files (no PyTorch needed) ---------------------------------------------------------------

def test_the_shipped_spec_pins_the_model_the_temperature_and_the_gate():
    spec = json.loads(SERVED.read_text())
    listed = dict(reversed(line.split()) for line in (ROOT / "weights" / "SHA256SUMS.txt").read_text().splitlines() if line)
    member = spec["members"][0]
    assert spec["release"] is True and spec["model_version"] == "cnn-resnet18-baseline-none-v1"
    assert member["temperature"] == 1.4213 and spec["ensemble_temperature"] == 1.0
    assert member["sha256"] == listed[member["checkpoint"]] and spec["ood_sha256"] == listed[spec["ood"]]


@pytest.mark.parametrize("drop", ["ood", "ood_sha256", "sha256"])
def test_a_release_spec_without_a_pinned_gate_or_model_is_refused(tmp_path, drop):
    spec = json.loads(SERVED.read_text())
    (spec["members"][0] if drop == "sha256" else spec).pop(drop)
    (tmp_path / "s.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="release spec is incomplete"):
        load_spec(tmp_path / "s.json")


def test_readme_names_both_files_and_the_served_spec():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    spec = json.loads(SERVED.read_text())
    for name in (spec["ood"], spec["members"][0]["checkpoint"], SERVED.name, "DERMASCAN_REQUIRE_MODEL"):
        assert name in readme, name


def test_a_configured_model_never_falls_back_to_made_up_results(monkeypatch):
    """PyTorch missing: starting with a real model configured must fail, not serve the mock."""
    pytest.importorskip("fastapi")
    from app.perception import default_perception
    monkeypatch.setitem(sys.modules, "torch", None)  # any `import torch` now raises ImportError
    monkeypatch.delitem(sys.modules, "perception.inference", raising=False)
    monkeypatch.setenv("DERMASCAN_ENSEMBLE", str(SERVED))
    with pytest.raises((ImportError, FileNotFoundError)):
        default_perception()


def test_demo_switch_refuses_made_up_results(monkeypatch):
    from app.perception import MockPerception, default_perception
    for name in ("DERMASCAN_ENSEMBLE", "DERMASCAN_CHECKPOINT", "DERMASCAN_REQUIRE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert isinstance(default_perception(), MockPerception)
    monkeypatch.setenv("DERMASCAN_REQUIRE_MODEL", "1")
    with pytest.raises(RuntimeError, match="no model is configured"):
        default_perception()


# --- the live path (PyTorch) ---------------------------------------------------------------------------------

def need_torch():
    if os.environ.get("DERMASCAN_CI_TORCH"):
        import torch  # a failure here is the point: this job must never skip the live path
        import torchvision  # noqa: F401
        return torch
    pytest.importorskip("torchvision")
    return pytest.importorskip("torch")


def lesion(seed: int) -> Image.Image:
    """A generated skin-toned picture with a darker blob and fine texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:225, 0:300]
    img = np.empty((225, 300, 3))
    img[:] = rng.normal((214, 168, 140), 6)
    img[((yy - 112) / (60 + 4 * (seed % 5))) ** 2 + ((xx - 150) / 80) ** 2 < 1] = rng.normal((115, 70, 48), 6)
    return Image.fromarray(np.clip(img + rng.normal(0, 14, img.shape), 0, 255).astype(np.uint8))


def encoded(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """The shipped spec next to stand-in files, laid out as the README describes."""
    torch = need_torch()
    from perception.inference import build_model, load_for_inference, pooled
    from perception.labels import CLASSES
    from perception.ood import Mahalanobis, OodGate, sharpness

    folder = tmp_path_factory.mktemp("weights")
    spec = json.loads(SERVED.read_text())
    torch.manual_seed(0)
    model = build_model("resnet18", dropout=0.3, pretrained=False)
    checkpoint = folder / spec["members"][0]["checkpoint"]
    torch.save({"model": model.state_dict(), "backbone": "resnet18", "classes": CLASSES,
                "args": {"dropout": 0.3, "size": 224}}, checkpoint)
    predictor = load_for_inference(checkpoint, device="cpu")
    with torch.no_grad():
        feats = np.concatenate([pooled(predictor._features(predictor.transform(lesion(s)).unsqueeze(0))) for s in range(40)])
    gate = OodGate(Mahalanobis.fit(feats[:30], np.arange(30) % 7), threshold=0.0, min_sharpness=0.3 * sharpness(lesion(0)),
                   meta={"member": spec["gradcam_member"], "model_version": spec["model_version"]})
    gate.threshold = 3 * float(gate.maha.score(feats[30:]).max())
    gate.save(folder / spec["ood"])
    repin(folder, spec)
    return folder


def repin(folder: Path, spec: dict | None = None) -> None:
    """Write the spec with the hashes of the files that are in the folder now."""
    spec = spec or json.loads((folder / SERVED.name).read_text())
    digest = lambda name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
    spec["members"][0]["sha256"], spec["ood_sha256"] = digest(spec["members"][0]["checkpoint"]), digest(spec["ood"])
    (folder / SERVED.name).write_text(json.dumps(spec))


@pytest.fixture
def copy(weights, tmp_path):
    import shutil
    return Path(shutil.copytree(weights, tmp_path / "weights"))


def start(folder: Path, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from app.main import create_app
    monkeypatch.setenv("DERMASCAN_ENSEMBLE", str(folder / SERVED.name))
    monkeypatch.setenv("DERMASCAN_REQUIRE_MODEL", "1")
    monkeypatch.delenv("DERMASCAN_THREADS", raising=False)
    return TestClient(create_app(db_path=tmp_path / "log.db"))


def assess(client, image: Image.Image, **form) -> dict:
    r = client.post("/api/assess", files={"image": ("a.png", encoded(image), "image/png")}, data={"clinician": "dr-a"} | form)
    assert r.status_code == 200, r.text
    return r.json()


def test_the_real_model_is_served_with_its_temperature_and_heatmap(weights, monkeypatch, tmp_path):
    torch = need_torch()
    from perception.inference import load_for_inference
    from perception.labels import CLASSES

    client = start(weights, monkeypatch, tmp_path)
    assert client.get("/health").json()["model_version"] == "cnn-resnet18-baseline-none-v1"
    image = lesion(35)
    c1 = assess(client, image, age="64", site="back")["c1"]
    assert "mock_case" not in c1 and c1["model_version"] == "cnn-resnet18-baseline-none-v1"

    # the same maths written out here: softmax(logits / T), with T from the shipped spec
    raw = load_for_inference(weights / "resnet18-baseline.pt", device="cpu")
    with torch.no_grad():
        logits = raw.model(raw.transform(image).unsqueeze(0))[0].double()
    calibrated, plain = torch.softmax(logits / 1.4213, 0), torch.softmax(logits, 0)
    served = torch.tensor([c1["probs"][c] for c in CLASSES], dtype=torch.float64)
    assert torch.allclose(served, calibrated, atol=1e-4)
    assert not torch.allclose(served, plain, atol=1e-3)  # leaving the temperature out would be noticed
    assert c1["heatmap_png_b64"] and c1["heatmap_class"] == CLASSES[int(logits.argmax())]


def test_the_gate_is_live(weights, monkeypatch, tmp_path):
    client = start(weights, monkeypatch, tmp_path)
    ok = assess(client, lesion(36))
    assert ok["c1"]["in_distribution"] and ok["c1"]["ood_score"] is not None
    assert ok["c2"]["urgency"] in ("urgent", "routine", "monitor")
    stripes = np.zeros((225, 300, 3), np.uint8)
    stripes[:, ::8] = (0, 255, 0)
    far = assess(client, Image.fromarray(stripes))
    assert far["c1"]["ood_reason"] == "out_of_scope" and far["c2"]["urgency"] == "cannot_assess"
    blurred = assess(client, lesion(36).filter(ImageFilter.GaussianBlur(6)))
    assert blurred["c1"]["ood_reason"] == "blurry" and blurred["c2"]["urgency"] == "cannot_assess"
    assert client.get(f"/api/cases/{far['case_id']}").json()["ood_reason"] == "out_of_scope"  # and it is logged


def _another_models_gate(folder):
    from perception.ood import OodGate
    gate = OodGate.load(folder / "ood-resnet18-baseline.npz")
    gate.meta["model_version"] = "cnn-convnext-small-288-none-v1"
    gate.save(folder / "ood-resnet18-baseline.npz")
    repin(folder)


def _wrong_size_gate(folder):
    from perception.ood import Mahalanobis, OodGate
    OodGate(Mahalanobis(np.zeros((7, 768)), np.eye(768)), 1.0, 1.0).save(folder / "ood-resnet18-baseline.npz")
    repin(folder)


def _unpinned_change(name):
    return lambda folder: (folder / name).write_bytes((folder / name).read_bytes() + b"x")


FAULTS = {
    "gate file missing": lambda f: (f / "ood-resnet18-baseline.npz").unlink(),
    "gate file changed": _unpinned_change("ood-resnet18-baseline.npz"),
    "gate file corrupted": lambda f: ((f / "ood-resnet18-baseline.npz").write_bytes(b"garbage"), repin(f)),
    "gate of another size": _wrong_size_gate,
    "gate of another model": _another_models_gate,
    "checkpoint missing": lambda f: (f / "resnet18-baseline.pt").unlink(),
    "checkpoint changed": _unpinned_change("resnet18-baseline.pt"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_the_server_refuses_to_start(copy, monkeypatch, tmp_path, fault):
    need_torch()
    FAULTS[fault](copy)
    with pytest.raises((FileNotFoundError, ValueError)):
        start(copy, monkeypatch, tmp_path)
