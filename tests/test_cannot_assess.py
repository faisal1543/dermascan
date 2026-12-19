"""DERM-28 done-when: a non-skin photo, a blurry image and a corrupt file all end in "cannot assess, refer".

The real check runs on the CNN's features, which need the weights (not in CI). Here a small stand-in
perception feeds the REAL gate (perception/ood.py) with colour statistics instead of CNN features, so
the whole path is tested: decode -> gate -> C1 in_distribution false -> fuzzy gate G1 -> cannot_assess
-> case log -> screen wording. The real thresholds come from perception/fit_ood.py on Kaggle.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.caselog import CaseLog  # noqa: E402
from app.main import create_app  # noqa: E402
from app.service import AssessmentService  # noqa: E402
from perception.imageio import decode_rgb  # noqa: E402
from perception.ood import Mahalanobis, OodGate, sharpness, upper_threshold  # noqa: E402

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"


def lesion(seed: int) -> Image.Image:
    """Skin-toned image with a darker blob and fine texture, like a dermoscopic photo."""
    rng = np.random.default_rng(seed)
    h, w = 225, 300
    yy, xx = np.mgrid[0:h, 0:w]
    blob = ((yy - h / 2) ** 2 / (h / 3) ** 2 + (xx - w / 2) ** 2 / (w / 3) ** 2) < 1
    img = np.empty((h, w, 3)); img[:] = rng.normal((214, 168, 140), 8)
    img[blob] = rng.normal((115, 70, 48), 8)
    img += rng.normal(0, 16, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def colour_features(rgb: Image.Image) -> np.ndarray:
    """Stand-in for the CNN's pooled features: mean and spread of each colour channel."""
    a = np.asarray(rgb, dtype=float) / 255
    return np.concatenate([a.mean(axis=(0, 1)), a.std(axis=(0, 1))])[None, :]


class StandInPerception:
    model_version = "standin-cnn-v0"

    def __init__(self):
        train = [lesion(s) for s in range(60)]
        val = [lesion(s) for s in range(100, 140)]
        maha = Mahalanobis.fit(np.vstack([colour_features(i) for i in train]), [0] * 60)
        d_val = maha.score(np.vstack([colour_features(i) for i in val]))
        self.gate = OodGate(maha, upper_threshold(d_val, 0.99),
                            0.5 * min(sharpness(i) for i in val))

    def c1(self, image: bytes, image_sha256: str) -> dict:
        rgb = decode_rgb(image)
        gate = self.gate.check(rgb, colour_features(rgb))
        probs = {"akiec": .02, "bcc": .03, "bkl": .10, "df": .01, "mel": .60, "nv": .23, "vasc": .01}
        return {"image_id": f"sha256:{image_sha256}", "probs": probs, "p_malignant": .65, "entropy": .55,
                **gate, "heatmap_png_b64": None, "model_version": self.model_version}


DB = Path(tempfile.mkdtemp()) / "caselog.db"
client = TestClient(create_app(AssessmentService(caselog=CaseLog(DB), perception=StandInPerception())))


def jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=92); return buf.getvalue()


def post(data: bytes):
    return client.post("/api/assess", files={"image": ("x.jpg", data, "image/jpeg")}, data={"clinician": "dr-a"})


def test_lesion_image_is_assessed():
    r = post(jpeg(lesion(500))).json()
    assert r["c1"]["in_distribution"] is True and r["c2"]["urgency"] != "cannot_assess"


def test_non_skin_photo_cannot_be_assessed_and_is_logged():
    sky = np.zeros((225, 300, 3)); sky[:] = (70, 130, 210)  # a blue sky with a green strip
    sky[150:] = (60, 150, 60)
    sky += np.random.default_rng(3).normal(0, 16, sky.shape)
    r = post(jpeg(Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8)))).json()
    assert r["c1"]["in_distribution"] is False and r["c1"]["ood_reason"] == "out_of_scope"
    assert r["c2"]["urgency"] == "cannot_assess" and r["c2"]["fired_rules"][0]["id"] == "G1"
    logged = client.get(f"/api/cases/{r['case_id']}").json()
    assert logged["recommended_urgency"] == "cannot_assess" and logged["in_distribution"] in (0, False)
    assert logged["ood_reason"] == "out_of_scope" and logged["ood_score"] is not None  # why it was refused (R12)


def test_blurry_image_cannot_be_assessed():
    r = post(jpeg(lesion(501).filter(ImageFilter.GaussianBlur(8)))).json()
    assert r["c1"]["ood_reason"] == "blurry" and r["c2"]["urgency"] == "cannot_assess"


def test_corrupt_file_is_refused_and_the_screen_says_cannot_assess():
    data = jpeg(lesion(502))
    r = post(data[: len(data) // 2])  # truncated JPEG
    assert r.status_code == 400 and r.json()["error"] == "invalid_image"
    js = (STATIC / "app.js").read_text()
    assert 'err.code === "invalid_image"' in js and "Cannot assess this file" in js


def test_screen_explains_each_reason_and_hides_the_heatmap_for_cannot_assess():
    js = (STATIC / "app.js").read_text()
    for reason in ("blurry", "out_of_scope"):
        assert f"  {reason}:" in js
    assert "Boolean(c1.heatmap_png_b64) && !cannot" in js
    assert "table.hidden = cannot" in js and "if (!cannot) Object.entries(c1.probs)" in js


def test_the_image_itself_is_never_stored():
    import hashlib
    from app.caselog import COLUMNS
    data = jpeg(lesion(503))
    r = post(data).json()
    row = client.get(f"/api/cases/{r['case_id']}").json()
    assert row["image_sha256"] == hashlib.sha256(data).hexdigest()
    assert not any("image" in c and c != "image_sha256" for c in COLUMNS)  # no image column
    assert all(len(str(v)) < 20_000 for v in row.values())                 # nothing image-sized in the row
    assert sorted(p.name for p in DB.parent.iterdir()) == ["caselog.db"]   # no other file written
