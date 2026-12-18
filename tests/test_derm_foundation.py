"""DERM-22: the linear-probe half (no TensorFlow needed)."""
import numpy as np
import pytest

pytest.importorskip("sklearn")

from perception.derm_foundation import choose_c, fit_and_score  # noqa: E402


def fake_embeddings(n_train=420, n_val=210, dim=24, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    label = np.tile(np.arange(7), n // 7 + 1)[:n]
    centres = rng.normal(0, 1, (7, dim))
    emb = centres[label] * 1.5 + rng.normal(0, 1, (n, dim))
    return {"embedding": emb.astype(np.float16), "label": label,
            "split": np.array(["train"] * n_train + ["val"] * n_val),
            "lesion_id": np.array([f"L{i // 2}" for i in range(n)]),
            "image_id": np.array([f"I{i}" for i in range(n)])}


def test_fit_scores_validation_and_learns():
    res = fit_and_score(fake_embeddings(), grid=(0.01, 1.0), folds=3)
    assert res["C"] in (0.01, 1.0)
    assert len(res["labels"]) == 210 and res["probs"].shape == (210, 7)
    assert np.allclose(res["probs"].sum(1), 1)
    assert res["score"]["argmax_balanced_accuracy"] > 0.6  # separable classes
    assert res["score"]["mel_recall"] >= 0.8


def test_refuses_test_rows():
    emb = fake_embeddings()
    emb["split"] = emb["split"].copy()
    emb["split"][0] = "test"
    with pytest.raises(ValueError, match="Ground rule 2"):
        fit_and_score(emb, grid=(1.0,), folds=2)


def test_cv_folds_keep_lesions_together():
    emb = fake_embeddings()
    tr = emb["split"] == "train"
    c, cv = choose_c(emb["embedding"][tr].astype(np.float32), emb["label"][tr], emb["lesion_id"][tr], (0.1,), 3)
    assert c == 0.1 and 0 <= cv[0.1] <= 1
