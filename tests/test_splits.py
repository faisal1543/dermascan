"""Ground rule 1: no lesion may appear in more than one split, and the frozen split never changes.

These tests never hold an image id or a diagnosis of a sealed row. The hash is taken from the raw bytes, and the other
checks stream the file and keep only the lesion number and the split name. That every class is in every split was checked
when the split was made (splits/README.md); it cannot change while the hash holds.
"""
import csv
import hashlib
from collections import Counter
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[1] / "splits" / "splits.csv"


def lesion_and_split():
    with open(SPLITS, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yield row["lesion_id"], row["split"]


def test_split_file_unchanged():
    """Ground rule 1: the frozen split must never change."""
    digest = hashlib.sha256(SPLITS.read_bytes()).hexdigest()
    assert digest == "98485423d758cae1ed8b7adf64c3e92d31a6afd4d48de7a26e89355238e34b38"


def test_no_lesion_spans_two_splits():
    first, leaking = {}, 0
    for lesion, split in lesion_and_split():
        leaking += first.setdefault(lesion, split) != split
    assert leaking == 0, f"{leaking} rows belong to a lesion that is also in another split"


def test_split_sizes():
    assert Counter(split for _, split in lesion_and_split()) == {"train": 7009, "val": 1503, "test": 1503}
