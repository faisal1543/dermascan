"""The sample inputs are drawn, valid where they should be, and small enough for git."""
import pytest

from app.errors import ApiError
from app.validation import check_image
from scripts import make_samples


def test_samples_behave_as_the_readme_says(tmp_path):
    make_samples.main(["--out", str(tmp_path)])
    for name in ("drawn-lesion.png", "drawn-lesion-blurred.png", "not-a-lesion.png"):
        data = (tmp_path / name).read_bytes()
        assert check_image(data).size == (600, 450) and len(data) < 1_000_000
    with pytest.raises(ApiError) as e:
        check_image((tmp_path / "not-an-image.png").read_bytes())
    assert e.value.code == "invalid_image"
