"""DERM-28: the out-of-scope check (numpy + Pillow, runs in CI)."""
import io

import numpy as np
import pytest
from PIL import Image, ImageFilter

from perception.imageio import decode_rgb
from perception.ood import (Mahalanobis, OodGate, auroc, lower_threshold, sharpness,
                            upper_threshold)


def textured(seed=0, size=(300, 225)) -> Image.Image:
    """A lesion-like test image: brown blob on skin tone with fine texture (sharp edges)."""
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    yy, xx = np.mgrid[0:h, 0:w]
    blob = ((yy - h / 2) ** 2 / (h / 3) ** 2 + (xx - w / 2) ** 2 / (w / 3) ** 2) < 1
    img = np.empty((h, w, 3)); img[:] = (214, 170, 140)
    img[blob] = (120, 70, 45)
    img += rng.normal(0, 18, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def test_sharpness_drops_when_blurred_and_ignores_size():
    sharp = textured()
    blurred = sharp.filter(ImageFilter.GaussianBlur(6))
    assert sharpness(blurred) < 0.1 * sharpness(sharp)
    big = sharp.resize((1200, 900), Image.NEAREST)  # same content, bigger file: similar score
    assert sharpness(big) == pytest.approx(sharpness(sharp), rel=0.5)


def test_mahalanobis_nearest_class_and_far_point():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (300, 5)); b = rng.normal(0, 1, (300, 5)) + 6
    maha = Mahalanobis.fit(np.vstack([a, b]), [0] * 300 + [1] * 300)
    near_a, near_b, far = maha.score([[0] * 5, [6] * 5, [30, -30, 30, -30, 30]])
    assert near_a < 2 and near_b < 2 and far > 100


def test_thresholds_are_validation_quantiles():
    v = np.arange(1, 101, dtype=float)
    assert upper_threshold(v, 0.99) == pytest.approx(99.01)
    assert lower_threshold(v, 0.99) == pytest.approx(1.99)


def test_auroc():
    assert auroc([1, 2, 3], [4, 5, 6]) == 1.0
    assert auroc([4, 5, 6], [1, 2, 3]) == 0.0
    assert auroc([1, 2], [1, 2]) == 0.5


def gate():
    rng = np.random.default_rng(2)
    maha = Mahalanobis.fit(rng.normal(0, 1, (400, 3)), rng.integers(0, 2, 400))
    return OodGate(maha, threshold=20.0, min_sharpness=0.2 * sharpness(textured()))


def test_gate_passes_in_scope_and_names_the_reason_when_not():
    g = gate()
    assert g.check(textured(), [0, 0, 0]) == {"in_distribution": True, "ood_score": pytest.approx(0, abs=0.5),
                                              "ood_reason": None}
    out = g.check(textured(), [40, 40, 40])
    assert out["in_distribution"] is False and out["ood_reason"] == "out_of_scope" and out["ood_score"] > 20
    blur = g.check(textured().filter(ImageFilter.GaussianBlur(6)), [0, 0, 0])
    assert blur["in_distribution"] is False and blur["ood_reason"] == "blurry"


def test_gate_save_and_load_round_trip(tmp_path):
    g = gate()
    g.meta = {"member": "convnext-small-288"}
    g.save(tmp_path / "ood.npz")
    h = OodGate.load(tmp_path / "ood.npz")
    assert h.threshold == g.threshold and h.min_sharpness == g.min_sharpness
    assert h.meta == {"member": "convnext-small-288"}
    assert np.allclose(h.maha.precision, g.maha.precision)


@pytest.mark.parametrize("fault, message", [
    ("not a zip", "not a readable gate"), ("truncated", "not a readable gate"), ("no means", "missing"),
    ("no threshold", "threshold is missing"), ("nan threshold", "threshold is missing"),
    ("wrong shape", "shapes do not fit"), ("nan means", "not finite"), ("text means", "not finite")])
def test_a_bad_gate_file_is_refused(tmp_path, fault, message):
    """Audit finding N12: a corrupted or incomplete gate must stop the start-up, not fail case by case."""
    path = tmp_path / "ood.npz"
    g = gate()
    if fault == "no threshold":
        g.threshold = None
    if fault == "nan threshold":
        g.threshold = float("nan")
    g.save(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    if fault == "not a zip":
        path.write_bytes(b"this is not a gate")
    elif fault == "truncated":
        path.write_bytes(path.read_bytes()[:200])
    elif fault == "no means":
        np.savez(path, meta=arrays["meta"], precision=arrays["precision"])
    elif fault == "wrong shape":
        np.savez(path, **arrays | {"precision": np.eye(5)})
    elif fault == "nan means":
        np.savez(path, **arrays | {"means": arrays["means"] * np.nan})
    elif fault == "text means":
        np.savez(path, **arrays | {"means": arrays["means"].astype(str)})
    with pytest.raises(ValueError, match=message):
        OodGate.load(path)


def test_a_gate_from_another_model_is_refused():
    g = gate()
    g.meta = {"member": "resnet18-baseline", "model_version": "v1"}
    g.check_fits(3, "v1", "resnet18-baseline")
    for args in ((512, "v1", "resnet18-baseline"), (3, "v2", "resnet18-baseline"), (3, "v1", "convnext")):
        with pytest.raises(ValueError, match="does not belong to this model"):
            g.check_fits(*args)


def test_gate_with_parts_missing_skips_them():
    assert OodGate().check(textured(), None)["in_distribution"] is True
    only_blur = OodGate(min_sharpness=1e9)
    assert only_blur.check(textured(), None)["ood_reason"] == "blurry"


def test_decode_rgb_applies_exif_orientation():
    img = Image.new("RGB", (40, 20), (200, 150, 120))
    exif = img.getexif(); exif[0x0112] = 6  # "rotate 90 CW to display"
    buf = io.BytesIO(); img.save(buf, "JPEG", exif=exif)
    assert decode_rgb(buf.getvalue()).size == (20, 40)
