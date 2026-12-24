"""The rehearsal record was copied by hand from Kaggle. Its counts must follow from the refused images and the saved predictions."""
import csv
from collections import Counter, defaultdict

from evaluation.guard import ROOT, TEST_RUN, split_rows
from reasoning.fuzzy import TriageEngine

RUN = ROOT / "results" / "derm32_rehearsal_2026-12-24"
FLIPPED = {"ISIC_0033481": "monitor"}  # the one image that differed between processor and graphics card


def test_gate_on_counts_follow_from_the_refused_images():
    refused = {r["image_id"]: r for r in csv.DictReader(open(RUN / "refused_images.csv", newline=""))}
    val = {r["image_id"]: r for r in split_rows("val")}
    assert len(refused) == 32 and set(refused) <= set(val)
    assert all(refused[i]["lesion_id"] == val[i]["lesion_id"] and refused[i]["dx"] == val[i]["dx"] for i in refused)
    assert Counter(r["dx"] for r in refused.values()) == {"nv": 21, "bkl": 9, "vasc": 1, "akiec": 1}

    engine, mel, malignant, images = TriageEngine(), defaultdict(list), defaultdict(list), Counter()
    with open(ROOT / "results/derm53_calibration/val_predictions_resnet18-baseline-none.csv", newline="") as f:
        for r in csv.DictReader(f):
            c1 = {k: float(v) for k, v in r.items() if k.startswith("p_") or k == "entropy"}
            c2 = engine.assess(c1, age=float(r["age"]) if r["age"] else None, site=r["localization"])
            if r["image_id"] in FLIPPED:
                assert c2["score"] == 35.0 and c2["urgency"] == "routine" and r["dx"] == "nv"
            u = "cannot_assess" if r["image_id"] in refused else FLIPPED.get(r["image_id"], c2["urgency"])
            lesion = val[r["image_id"]]["lesion_id"]
            if r["dx"] == "mel":
                mel[lesion].append(u == "urgent")
            if r["dx"] in ("mel", "bcc", "akiec"):
                malignant[lesion].append(u != "monitor")
                images["malignant referred"] += u != "monitor"
            else:
                images["benign urgent"] += u == "urgent"
    assert (sum(map(all, mel.values())), len(mel)) == (79, 92)
    assert (sum(map(all, malignant.values())), len(malignant)) == (165, 176)
    assert images == {"malignant referred": 281, "benign urgent": 233}


def test_the_rehearsal_left_no_test_run():
    assert not TEST_RUN.exists() or not any(TEST_RUN.iterdir())
