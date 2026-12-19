"""R13: the O6 timing script's selection, statistics and mock refusal (no model needed)."""
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import time_o6  # noqa: E402


def test_image_list_is_fixed_validation_only():
    ids = time_o6.IMAGE_LIST.read_text().split()
    assert ids == time_o6.choose_images() and len(ids) == 50 and len(set(ids)) == 50
    import csv
    split = {r["image_id"]: r["split"] for r in csv.DictReader(open(time_o6.ROOT / "splits" / "splits.csv"))
             if r["image_id"] in set(ids)}
    assert set(split.values()) == {"val"}


def test_nearest_rank_percentile():
    v = [float(i) for i in range(1, 51)]  # 1..50
    assert time_o6.nearest_rank(v, 95) == 48.0 and time_o6.nearest_rank(v, 50) == 25.0
    s = time_o6.summary(v)
    assert s["p95_s"] == 48.0 and s["n"] == 50


def test_mock_perception_is_refused_and_allowed_only_for_tests():
    pytest.importorskip("fastapi")
    buf = io.BytesIO()
    Image.new("RGB", (60, 45), (180, 120, 90)).save(buf, "JPEG")
    with pytest.raises(SystemExit):
        time_o6.run([buf.getvalue()] * 4)
    res = time_o6.run([buf.getvalue()] * 4, allow_mock=True)
    assert res["per_case"]["n"] == 4 and res["meets_criterion"] is False  # not 50 images, so never a pass
