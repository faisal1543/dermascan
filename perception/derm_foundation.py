"""DERM-22: Derm Foundation embeddings + a linear classifier, compared with the CNNs (validation only).

Derm Foundation (Google Health AI Developer Foundations; Hugging Face `google/derm-foundation`, gated: accept the
terms on the model page first) is a BiT-M ResNet101x3 that maps a 448 x 448 skin image to a 6,144-d embedding.
A linear classifier on frozen embeddings is the cheap way to use it (model card; Steiner et al., 2024).

Two steps:

1. embed (TensorFlow, CPU only: the published model is compiled for CPU; ~3 s per image on Kaggle,
   about 7 h for train + val, resumable): train and validation images only, never test (Ground rule 2).
       python -m perception.derm_foundation embed --images /kaggle/input --out runs/derm22/embeddings.npz
   Needs HF_TOKEN in the environment (a read token from an account that accepted the terms).

2. fit (numpy + scikit-learn, any CPU):
       python -m perception.derm_foundation fit --embeddings runs/derm22/embeddings.npz \
           --compare runs/eval/*.npz --out results/derm22_derm_foundation
   Multinomial logistic regression with balanced class weights. C is chosen by lesion-grouped 5-fold CV on
   train (balanced accuracy). Then the model is refitted on all of train and scored on validation the same way as
   DERM-26: temperature by validation NLL, melanoma threshold = largest with recall >= 0.80, balanced accuracy
   at that threshold, ECE, and paired lesion-grouped bootstraps against the ResNet-18 baseline and the ensembles.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perception.calibration import fit_temperature, softmax
from perception.labels import CLASS_TO_INDEX, CLASSES
from perception.metrics import balanced_accuracy
from perception.select_model import grouped_bootstrap_diff, load_runs, score

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/derm-foundation"
SIZE = 448
C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)


# ------------------------------------------------------------------ step 1: embeddings (TensorFlow)
def _example(png: bytes) -> bytes:
    import tensorflow as tf

    feat = {"image/encoded": tf.train.Feature(bytes_list=tf.train.BytesList(value=[png]))}
    return tf.train.Example(features=tf.train.Features(feature=feat)).SerializeToString()


def _png_448(path: Path) -> bytes:
    from PIL import Image

    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, "PNG")
    return buf.getvalue()


def embed(images_root: Path, splits_csv: Path, out: Path, batch: int = 16, part_size: int = 512) -> None:
    """Embeddings for train + val, saved in parts so a stopped run resumes where it left off.

    The published SavedModel is a jax2tf export compiled for CPU only ("platform CUDA is not among the
    platforms required by the module: [CPU]"), so the GPU is hidden. About 3 s per image on the CPUs of a Kaggle
    GPU T4 machine, 5.7 s in a CPU-only session (too slow for the 12-hour limit).
    """
    import os
    import time

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before TensorFlow is imported
    import tensorflow as tf
    from huggingface_hub import snapshot_download

    from perception.train import index_images

    splits = pd.read_csv(splits_csv)
    df = splits[splits["split"].isin(["train", "val"])].reset_index(drop=True)  # Ground rule 2
    index = index_images(images_root)
    missing = (~df["image_id"].isin(index)).sum()
    if missing:
        raise FileNotFoundError(f"{missing} train/val images not found under {images_root}")
    model_dir = snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN"))
    infer = tf.saved_model.load(model_dir).signatures["serving_default"]
    parts_dir = out.parent / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_parts = -(-len(df) // part_size)
    for k in range(n_parts):
        part = parts_dir / f"part_{k:03d}.npy"
        if part.exists():
            continue
        ids = df["image_id"].iloc[k * part_size:(k + 1) * part_size].tolist()
        embs = []
        for start in range(0, len(ids), batch):
            examples = tf.constant([_example(_png_448(index[i])) for i in ids[start:start + batch]])
            e = infer(inputs=examples)["embedding"].numpy()
            embs.append(e.reshape(e.shape[0], -1).astype(np.float16))
        np.save(part, np.concatenate(embs))
        done = min((k + 1) * part_size, len(df))
        print(f"{done}/{len(df)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    emb = np.concatenate([np.load(parts_dir / f"part_{k:03d}.npy") for k in range(n_parts)])
    if len(emb) != len(df):
        raise RuntimeError(f"{len(emb)} embeddings for {len(df)} images")
    np.savez_compressed(out, embedding=emb, image_id=df["image_id"].to_numpy(dtype=str),
                        lesion_id=df["lesion_id"].to_numpy(dtype=str), split=df["split"].to_numpy(dtype=str),
                        label=df["dx"].map(CLASS_TO_INDEX).to_numpy())


# ------------------------------------------------------------------ step 2: linear classifier (numpy/sklearn)
def _model(c: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))


def choose_c(x, y, groups, grid=C_GRID, folds: int = 5, seed: int = 42) -> tuple[float, dict]:
    """C with the best mean balanced accuracy (argmax) over lesion-grouped folds of the training set."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % folds))  # shuffled, lesion-grouped
    fold = np.array([fold_of[g] for g in groups])
    cv = {}
    for c in grid:
        scores = []
        for k in range(folds):
            tr, te = fold != k, fold == k
            m = _model(c).fit(x[tr], y[tr])
            scores.append(balanced_accuracy(y[te], m.predict(x[te])))
        cv[c] = float(np.mean(scores))
    return max(cv, key=cv.get), cv


def fit_and_score(emb: dict, grid=C_GRID, folds: int = 5) -> dict:
    split = emb["split"]
    if "test" in set(split):
        raise ValueError("embeddings include test images (Ground rule 2)")
    x = emb["embedding"].astype(np.float32)
    y = emb["label"].astype(int)
    tr, va = split == "train", split == "val"
    c, cv = choose_c(x[tr], y[tr], emb["lesion_id"][tr], grid, folds)
    model = _model(c).fit(x[tr], y[tr])
    logits = model.decision_function(x[va])
    t = fit_temperature(logits, y[va])
    probs = softmax(logits, t)
    s = score(probs, y[va])
    return {"C": c, "cv_balanced_accuracy": cv, "temperature": round(t, 4), "score": s, "probs": probs,
            "labels": y[va], "image_id": emb["image_id"][va], "lesion_id": emb["lesion_id"][va]}


def comparisons(res: dict, runs: dict, selection: dict) -> dict:
    """Paired lesion-grouped bootstraps of BA (at each model's own validation threshold): DF minus each CNN."""
    ref = next(iter(runs.values()))
    order = pd.Series(np.arange(len(res["image_id"])), index=res["image_id"])
    idx = order.loc[ref["image_id"]].to_numpy()  # align DF rows to the eval files' order
    labels = res["labels"][idx]
    df_pred = res["score"]["_pred"][idx]
    out = {}
    others = {"resnet18-baseline (no TTA)": (["resnet18-baseline"], "none"),
              "ensemble-top3": (selection["ensemble-top3|dihedral8"]["members"], "dihedral8"),
              "ensemble-all": (selection["ensemble-all|dihedral8"]["members"], "dihedral8")}
    for name, (members, mode) in others.items():
        cal = []
        for m in members:
            lg = runs[m][f"logits_{mode}"]
            cal.append(softmax(lg, fit_temperature(lg, labels)))
        if len(cal) == 1:
            probs = cal[0]
        else:
            lm = np.log(np.clip(np.mean(cal, axis=0), 1e-12, 1))
            probs = softmax(lm, fit_temperature(lm, labels))
        other = score(probs, labels)
        boot = grouped_bootstrap_diff(labels, df_pred, other["_pred"], ref["lesion_id"])
        out[name] = {"balanced_accuracy": other["balanced_accuracy"], "mel_precision": other["mel_precision"],
                     "df_minus_this": boot}
    return out


def write(res: dict, comp: dict | None, out: Path, metadata: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    s = res["score"]
    probs = res["probs"]
    df = pd.DataFrame(probs, columns=[f"p_{c}" for c in CLASSES])
    df.insert(0, "image_id", res["image_id"])
    df["p_malignant"] = df[["p_mel", "p_bcc", "p_akiec"]].sum(axis=1)
    q = np.clip(probs, 1e-12, 1)
    df["entropy"] = -(q * np.log(q)).sum(1) / np.log(len(CLASSES))
    df["model_version"] = "derm-foundation-logreg-v1"
    meta = pd.read_csv(metadata)[["image_id", "dx", "age", "sex", "localization"]]
    meta.merge(df, on="image_id", validate="one_to_one").round(6).to_csv(out / "val_predictions.csv", index=False)
    summary = {"model": MODEL_ID, "classifier": "StandardScaler + LogisticRegression (balanced, multinomial)",
               "C": res["C"], "cv_balanced_accuracy": res["cv_balanced_accuracy"], "temperature": res["temperature"],
               **{k: v for k, v in s.items() if not k.startswith("_")}, "comparisons": comp}
    (out / "result.json").write_text(json.dumps(summary, indent=1, default=float))
    lines = ["# DERM-22: Derm Foundation + linear classifier vs the CNNs (validation)", "",
             f"Validation n = {len(res['labels']):,}. Classifier C = {res['C']} (lesion-grouped 5-fold CV on train). "
             f"Temperature {res['temperature']}. No test image was "
             "used and no prediction was made for one.", "",
             "| Model | BA at mel recall ≥ 0.80 | Mel precision | Argmax BA | ECE |", "|---|---|---|---|---|",
             f"| Derm Foundation + logistic regression | **{s['balanced_accuracy']:.3f}** | {s['mel_precision']:.3f} | "
             f"{s['argmax_balanced_accuracy']:.3f} | {s['ece']:.3f} |"]
    for name, c in (comp or {}).items():
        lines.append(f"| {name} | {c['balanced_accuracy']:.3f} | {c['mel_precision']:.3f} | | |")
    if comp:
        lines += ["", "Paired lesion-grouped bootstrap of BA (Derm Foundation minus each model, 2,000 resamples):", ""]
        for name, c in comp.items():
            b = c["df_minus_this"]
            verdict = "higher" if b["ci_low"] > 0 else "lower" if b["ci_high"] < 0 else "no clear difference"
            lines.append(f"- vs {name}: {b['diff']:+.3f} (95% CI {b['ci_low']:+.3f} to {b['ci_high']:+.3f}): {verdict}")
    lines += ["", "Per class (at the threshold):", "", "| Class | n | Recall | Precision |", "|---|---|---|---|"]
    lines += [f"| {r['class']} | {r['n']} | {r['recall']:.3f} | {r['precision']:.3f} |" for r in s["per_class"]]
    (out / "comparison.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DERM-22 Derm Foundation linear probe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--images", type=Path, required=True)
    e.add_argument("--splits", type=Path, default=ROOT / "splits" / "splits.csv")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--batch", type=int, default=16)
    f = sub.add_parser("fit")
    f.add_argument("--embeddings", type=Path, required=True)
    f.add_argument("--compare", nargs="*", default=[])
    f.add_argument("--selection", type=Path, default=ROOT / "results" / "derm26_selection" / "selection.json")
    f.add_argument("--metadata", type=Path,
                   default=ROOT / "results" / "derm14_resnet18_baseline" / "val_predictions.csv")
    f.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "embed":
        embed(args.images, args.splits, args.out, args.batch)
        return 0
    z = np.load(args.embeddings, allow_pickle=False)
    res = fit_and_score({k: z[k] for k in z.files})
    comp = None
    if args.compare:
        sel = json.loads(args.selection.read_text())["candidates"]
        comp = comparisons(res, load_runs(args.compare), sel)
    write(res, comp, args.out, args.metadata)
    print((args.out / "comparison.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
