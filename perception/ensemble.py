"""Serve the DERM-26 ensemble in the live app (DERM-28), with exactly the maths that was scored on validation.

The validation selection (perception/select_model.py) computed, for each member m:
    p_m = softmax( log(mean over TTA views of softmax(logits_v)) / T_m )
and for the ensemble:
    p   = softmax( log(mean over members of p_m) / T_ens )
This module repeats that for one image. The temperatures come from the selection output, not from the
checkpoints (the DERM-14 checkpoint predates stored temperatures), so a spec file pins them:

    {
      "model_version": "cnn-ensemble-all-v1",
      "tta": "dihedral8",
      "ensemble_temperature": 0.62,
      "gradcam_member": "convnext-small-288",
      "members": [{"name": "resnet18-baseline", "checkpoint": "weights/resnet18-baseline.pt", "temperature": 1.29}, ...]
    }

Optional: "sha256" for a member, and "ood" with "ood_sha256" for the out-of-scope gate. Both files are checked at
start-up. With "release": true (the served spec) all of them are required, so the app cannot start without the gate.

Make it from a selection run:  python -m perception.ensemble --selection selection.json \
    --candidate "ensemble-all|dihedral8" --weights-dir weights --out weights/ensemble.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from perception.calibration import softmax
from perception.imageio import decode_rgb
from perception.labels import CLASSES

TTA_MODES = ("none", "flip4", "dihedral8")


# ---------------------------------------------------------------- numpy core (tested in CI)
def member_probs(view_probs: np.ndarray, temperature: float) -> np.ndarray:
    """view_probs: (views, classes) softmax per TTA view -> calibrated member probabilities (classes,)."""
    log_mean = np.log(np.clip(np.asarray(view_probs, dtype=float).mean(axis=0), 1e-12, 1.0))
    return softmax(log_mean[None, :], temperature)[0]


def combine(member_prob_list, ensemble_temperature: float) -> np.ndarray:
    """Equal-weight mean of calibrated member probabilities, then the ensemble temperature."""
    mean = np.mean(np.asarray(member_prob_list, dtype=float), axis=0)
    return softmax(np.log(np.clip(mean, 1e-12, 1.0))[None, :], ensemble_temperature)[0]


def verify_sha256(path: Path, expected: str) -> None:
    """Raise if the file exists and its SHA-256 differs from the spec (a missing checkpoint fails at load)."""
    import hashlib

    if not path.is_file():
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected.lower():
        raise ValueError(f"{path.name} does not match the release hash in the spec "
                         f"(expected {expected[:12]}…, got {h.hexdigest()[:12]}…): wrong or corrupted file")


def check_release(spec: dict) -> None:
    """A spec marked "release": true is the one served to people: model, temperature and gate must all be pinned."""
    problems = [f"member {m.get('name')} has no sha256" for m in spec["members"] if not m.get("sha256")]
    if not spec.get("ood"):
        problems.append("it has no out-of-scope gate ('ood')")
    elif not spec.get("ood_sha256"):
        problems.append("the gate has no 'ood_sha256'")
    if problems:
        raise ValueError("this release spec is incomplete: " + "; ".join(problems))


def load_spec(path: str | Path, gate: bool = True) -> dict:
    """Read and check a spec; member and gate paths become absolute. gate=False (perception/fit_ood.py only) ignores
    the gate, because that script is what makes the gate file."""
    spec = json.loads(Path(path).read_text())
    missing = {"model_version", "tta", "ensemble_temperature", "members"} - set(spec)
    if missing:
        raise ValueError(f"ensemble spec is missing {sorted(missing)}")
    if spec["tta"] not in TTA_MODES:
        raise ValueError(f"tta must be one of {TTA_MODES}")
    if not spec["members"]:
        raise ValueError("ensemble spec has no members")
    if not gate:
        spec.pop("ood", None)
    elif spec.get("release"):
        check_release(spec)
    base = Path(path).parent
    for m in spec["members"]:
        if not {"name", "checkpoint", "temperature"} <= set(m):
            raise ValueError(f"member needs name, checkpoint and temperature: {m}")
        ckpt = Path(m["checkpoint"])
        m["checkpoint"] = str(ckpt if ckpt.is_absolute() else base / ckpt)
        if m.get("sha256"):  # QR5: the release weights are identified by hash; a different file stops start-up
            verify_sha256(Path(m["checkpoint"]), m["sha256"])
    if spec.get("ood"):  # optional OodGate .npz from perception/fit_ood.py (DERM-28)
        ood = Path(spec["ood"])
        ood = ood if ood.is_absolute() else base / ood
        if not ood.is_file():
            raise FileNotFoundError(f"out-of-scope gate file not found: {ood} (README, 'Run the real system')")
        if not spec.get("ood_sha256"):
            raise ValueError("a spec with an 'ood' gate also needs 'ood_sha256'")
        verify_sha256(ood, spec["ood_sha256"])
        spec["ood"] = str(ood)
    names = [m["name"] for m in spec["members"]]
    spec.setdefault("gradcam_member", names[0])
    if spec["gradcam_member"] not in names:
        raise ValueError("gradcam_member must be one of the members")
    return spec


def spec_from_selection(selection: dict, candidate: str, weights_dir: str) -> dict:
    """Build a spec from select_model's selection.json for an ensemble candidate."""
    cands = selection["candidates"]
    if candidate not in cands:
        raise ValueError(f"{candidate} not in selection; have {sorted(cands)[:5]}...")
    c = cands[candidate]
    tta = c["tta"]
    members = [{"name": n, "checkpoint": f"{n}.pt", "temperature": cands[f"{n}|{tta}"]["temperature"]}
               for n in c["members"]]
    best_single = max(c["members"], key=lambda n: cands[f"{n}|{tta}"]["balanced_accuracy"])
    name = candidate.split("|")[0]
    return {"model_version": f"cnn-{name}-v1", "tta": tta, "ensemble_temperature": c["temperature"],
            "mel_threshold_validation": c["threshold"], "gradcam_member": best_single, "members": members,
            "source": f"perception.select_model candidate {candidate}; weights in {weights_dir}"}


# ---------------------------------------------------------------- torch predictor
class EnsemblePredictor:
    """Live C1 from several checkpoints with TTA; Grad-CAM from one member."""

    def __init__(self, spec: dict, device: str | None = None):
        import torch

        from perception.inference import load_for_inference

        self.torch = torch
        self.spec = spec
        self.model_version = spec["model_version"]
        self.tta = spec["tta"]
        self.members = [(m, load_for_inference(m["checkpoint"], device=device)) for m in spec["members"]]
        self.gradcam = dict((m["name"], p) for m, p in self.members)[spec["gradcam_member"]]
        if spec.get("ood"):  # the OOD check scores the Grad-CAM member's features (fit_ood fits the same)
            from perception.ood import OodGate
            gate = OodGate.load(spec["ood"])
            gate.check_fits(self.gradcam.feature_size(), spec["model_version"], spec["gradcam_member"])
            self.gradcam.ood = gate
        self._single = self._single_pass_ok(spec, self.members)
        if self._single:  # one model, no TTA: the Grad-CAM pass alone gives the scored probabilities
            self.members[0][1].temperature = float(spec["members"][0]["temperature"])

    @staticmethod
    def _single_pass_ok(spec: dict, members) -> bool:
        """True when one forward pass is enough: one member, no TTA and ensemble temperature 1.

        Then member_probs + combine reduce to softmax(logits / T_member), which is exactly what the
        member's own Predictor.c1 computes when its temperature is set to T_member. Saves a second
        forward pass per case (O6; PR #20 review)."""
        return len(members) == 1 and spec["tta"] == "none" and float(spec["ensemble_temperature"]) == 1.0

    def _views(self, x):
        torch = self.torch
        if self.tta == "none":
            return [x]
        if self.tta == "flip4":
            return [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]
        rots = [torch.rot90(x, k, dims=(-2, -1)) for k in range(4)]
        return rots + [r.flip(-1) for r in rots]

    def c1(self, image: bytes, image_sha256: str | None = None) -> dict:
        import hashlib

        image_sha256 = image_sha256 or hashlib.sha256(image).hexdigest()
        source = {"heatmap_source": self.spec["gradcam_member"]}
        if self._single:
            return self.gradcam.c1(image, image_sha256, heatmap=True) | source | {
                "model_version": self.model_version}
        torch = self.torch
        rgb = decode_rgb(image)
        member_p = []
        with torch.no_grad():
            for m, pred in self.members:
                x = pred.transform(rgb).unsqueeze(0).to(pred.device)
                views = torch.cat(self._views(x))
                vp = torch.softmax(pred.model(views).float(), dim=1).cpu().numpy()
                member_p.append(member_probs(vp, m["temperature"]))
        probs = combine(member_p, self.spec["ensemble_temperature"])
        base = self.gradcam.c1(image, image_sha256, heatmap=True)  # heatmap from the chosen member
        p = {c: round(float(v), 6) for c, v in zip(CLASSES, probs)}
        q = np.clip(probs, 1e-12, 1)
        return base | source | {
            "probs": p,
            "p_malignant": round(p["mel"] + p["bcc"] + p["akiec"], 4),
            "entropy": round(float(-(q * np.log(q)).sum() / np.log(len(CLASSES))), 4),
            "model_version": self.model_version,
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write an ensemble spec from a DERM-26 selection.json")
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--candidate", default=None, help="default: the selection's winner")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    sel = json.loads(args.selection.read_text())
    spec = spec_from_selection(sel, args.candidate or sel["winner"], args.weights_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=2))
    print(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
