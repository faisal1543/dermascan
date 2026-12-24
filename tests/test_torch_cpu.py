"""Smoke tests of the live perception path on CPU PyTorch (R11).

The light CI job has no torch, so these tests are skipped there. The `torch-cpu` job runs them. A randomly
initialised ResNet-18 (no download) is saved in the same checkpoint format as perception/train.py. It then goes
through the code the API runs: loading, C1, temperature, Grad-CAM, the OOD gate, the ensemble spec, and the
DERM-32 prediction stage with the real fuzzy layer.
"""
import base64
import io
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402

from perception.inference import build_model, load_for_inference  # noqa: E402
from perception.labels import CLASSES  # noqa: E402

torch.manual_seed(0)


def png(seed=0, size=(320, 240)):
    rng = np.random.default_rng(seed)
    arr = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("w") / "best.pt"
    model = build_model("resnet18", dropout=0.3, pretrained=False)
    torch.save({"model": model.state_dict(), "backbone": "resnet18", "classes": CLASSES, "epoch": 1,
                "args": {"dropout": 0.3, "size": 224}, "temperature": 1.5}, path)
    return path


def test_c1_contract(checkpoint):
    c1 = load_for_inference(checkpoint, device="cpu", model_version="cnn-test-v1").c1(png())
    assert list(c1["probs"]) == CLASSES
    assert abs(sum(c1["probs"].values()) - 1) < 1e-4
    assert c1["p_malignant"] == pytest.approx(c1["probs"]["mel"] + c1["probs"]["bcc"] + c1["probs"]["akiec"], abs=1e-3)
    assert 0 <= c1["entropy"] <= 1 and c1["in_distribution"] is True and c1["ood_score"] is None
    heat = Image.open(io.BytesIO(base64.b64decode(c1["heatmap_png_b64"])))
    assert heat.size == (224, 224)
    assert c1["model_version"] == "cnn-test-v1"


def test_temperature_spreads_probabilities_without_changing_the_top_class(checkpoint):
    p = load_for_inference(checkpoint, device="cpu")
    image = png(1)
    p.temperature = 1.0
    low = p.c1(image, heatmap=False)
    p.temperature = 5.0
    high = p.c1(image, heatmap=False)
    assert high["entropy"] > low["entropy"]
    assert max(low["probs"], key=low["probs"].get) == max(high["probs"], key=high["probs"].get)


def test_bad_checkpoints_fail_at_load(tmp_path, checkpoint):
    with pytest.raises(FileNotFoundError):
        load_for_inference(tmp_path / "missing.pt", device="cpu")
    ckpt = torch.load(checkpoint, weights_only=True)
    ckpt["classes"] = list(reversed(CLASSES))
    torch.save(ckpt, tmp_path / "wrong_order.pt")
    with pytest.raises(ValueError):
        load_for_inference(tmp_path / "wrong_order.pt", device="cpu")


def test_ood_gate_refuses_far_images(checkpoint, tmp_path):
    from perception.inference import pooled
    from perception.ood import Mahalanobis, OodGate

    p = load_for_inference(checkpoint, device="cpu")
    feats = []
    for s in range(10):
        x = p.transform(Image.open(io.BytesIO(png(s))).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            feats.append(pooled(p._features(x))[0])
    feats = np.stack(feats)
    assert feats.shape[1] == 512  # ResNet-18 pooled features
    gate = OodGate(Mahalanobis.fit(feats, np.zeros(len(feats))), threshold=-1.0,  # every distance is above -1
                   min_sharpness=0.0)
    gate.save(tmp_path / "gate.npz")
    p = load_for_inference(checkpoint, device="cpu", ood=tmp_path / "gate.npz")
    c1 = p.c1(png(99))
    assert c1["in_distribution"] is False and c1["ood_reason"] == "out_of_scope" and c1["ood_score"] is not None


def test_single_member_spec_matches_the_member_and_tta_ensemble_is_valid(checkpoint, tmp_path):
    from perception.ensemble import EnsemblePredictor, load_spec

    spec_path = tmp_path / "single.json"
    spec_path.write_text(json.dumps({"model_version": "cnn-test-single-v1", "tta": "none", "ensemble_temperature": 1.0,
                                     "members": [{"name": "m", "checkpoint": str(checkpoint), "temperature": 1.5}]}))
    single = EnsemblePredictor(load_spec(spec_path), device="cpu")
    member = load_for_inference(checkpoint, device="cpu")
    member.temperature = 1.5
    image = png(3)
    a, b = single.c1(image)["probs"], member.c1(image, heatmap=False)["probs"]
    assert all(abs(a[c] - b[c]) < 1e-5 for c in CLASSES)

    spec_path.write_text(json.dumps({"model_version": "cnn-test-ens-v1", "tta": "flip4", "ensemble_temperature": 1.0,
                                     "members": [{"name": "a", "checkpoint": str(checkpoint), "temperature": 1.5},
                                                 {"name": "b", "checkpoint": str(checkpoint), "temperature": 2.0}]}))
    c1 = EnsemblePredictor(load_spec(spec_path), device="cpu").c1(image)
    assert abs(sum(c1["probs"].values()) - 1) < 1e-4 and c1["heatmap_source"] == "a"


def test_live_path_through_the_fuzzy_layer(checkpoint):
    """The DERM-32 prediction stage on the real predictor and rules gives a valid assessed row."""
    evaluation_predict = pytest.importorskip("evaluation.predict")
    from perception.imageio import decode_rgb
    from reasoning.fuzzy import TriageEngine

    p = load_for_inference(checkpoint, device="cpu")
    row = evaluation_predict.predict_one("img", lambda _: png(5), decode_rgb, p, TriageEngine(),
                                         {"age": 55.0, "localization": "back"})
    assert row["status"] == "assessed" and row["urgency"] in ("urgent", "routine", "monitor")


def test_heatmap_explains_the_top_class(checkpoint):
    """The Grad-CAM is worked out here a second time for the most likely class. Explaining another class would differ."""
    from perception.inference import colourise

    p = load_for_inference(checkpoint, device="cpu")
    rgb = Image.open(io.BytesIO(png(7))).convert("RGB")
    served = np.asarray(Image.open(io.BytesIO(base64.b64decode(p.c1(png(7))["heatmap_png_b64"]))), float)

    def expected(cls):
        fmap = p._features(p.transform(rgb).unsqueeze(0)).detach().requires_grad_(True)
        logits = p._head(fmap)[0]
        logits[int(logits.argsort(descending=True)[cls])].backward()
        cam = torch.relu((fmap.grad.mean(dim=(2, 3), keepdim=True) * fmap).sum(1))[0].detach().numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam
        crop = p.crop(rgb)
        overlay = colourise(np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR), float) / 255)
        return (0.55 * np.asarray(crop, float) + 0.45 * overlay).astype(np.uint8).astype(float)

    assert np.abs(served - expected(0)).max() <= 2
    assert np.abs(served - expected(-1)).mean() > 2  # the least likely class gives a visibly different map


def test_training_table_drops_test_rows(tmp_path):
    """Ground rule 2, on made-up rows: rows marked `test` never reach training or validation."""
    from perception.train import load_table

    rows = [("ISIC_1", "L1", "mel", "train"), ("ISIC_2", "L2", "nv", "val"), ("ISIC_3", "L3", "bcc", "test")]
    (tmp_path / "splits.csv").write_text("image_id,lesion_id,dx,split\n" + "\n".join(",".join(r) for r in rows))
    (tmp_path / "HAM10000_metadata.csv").write_text(
        "image_id,age,sex,localization\n" + "\n".join(f"{r[0]},50,male,back" for r in rows))
    for r in rows:
        (tmp_path / f"{r[0]}.jpg").write_bytes(b"x")
    table = load_table(tmp_path, tmp_path / "splits.csv")
    assert set(table["split"]) == {"train", "val"} and "ISIC_3" not in set(table["image_id"])
