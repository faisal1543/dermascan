"""Run a trained checkpoint on one image and return contract C1 (live form). DERM-17.

    from perception.inference import load_for_inference
    predictor = load_for_inference("runs/resnet18-baseline/best.pt")
    c1 = predictor.c1(image_bytes)

Uses the same evaluation transform as training (resize, centre crop, ImageNet normalisation), so
live outputs match the validation numbers. The temperature stored in the checkpoint (perception/
calibration.py) is applied when present; older checkpoints (DERM-14) have none and use T = 1.

Out-of-scope check (DERM-28): pass an OodGate (perception/ood.py) and C1 gets `in_distribution`,
`ood_score` and `ood_reason` from the sharpness test and the Mahalanobis distance on the pooled
features of the same forward pass. Without a gate, `in_distribution` is true and `ood_score` is null.
"""
from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from perception.imageio import decode_rgb

from perception.labels import CLASSES, MALIGNANT

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def eval_transform(size: int = 224):
    """Identical to the evaluation transform in perception/train.py."""
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_model(backbone: str, dropout: float = 0.0, pretrained: bool = True) -> nn.Module:
    """Same architecture as training. pretrained=False for inference (weights come from the checkpoint)."""
    if backbone == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, len(CLASSES)))
        return m
    import timm  # other backbones (efficientnet_b0, convnext_tiny) for DERM-18

    return timm.create_model(backbone, pretrained=pretrained, num_classes=len(CLASSES), drop_rate=dropout)


def split_model(model: nn.Module):
    """(features, head): features returns the last convolutional map, head turns it into logits."""
    if isinstance(model, models.ResNet):
        def features(x):
            m = model
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            return m.layer4(m.layer3(m.layer2(m.layer1(x))))

        def head(f):
            return model.fc(torch.flatten(model.avgpool(f), 1))
        return features, head
    return model.forward_features, model.forward_head  # timm models


def colourise(cam: np.ndarray) -> np.ndarray:
    """0-1 map -> RGB uint8 with a simple blue-green-yellow-red ramp (no matplotlib needed)."""
    x = np.clip(cam, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def pooled(fmap: torch.Tensor) -> np.ndarray:
    """Global average of the last feature map: the vector the OOD check scores (and fit_ood fits on)."""
    return fmap.detach().float().mean(dim=(2, 3)).cpu().numpy()


class Predictor:
    def __init__(self, model: nn.Module, model_version: str, temperature: float = 1.0, size: int = 224,
                 device: str | torch.device = "cpu", ood=None):
        self.device = torch.device(device)
        self.ood = ood  # perception.ood.OodGate or None
        self.model = model.to(self.device).eval()
        self.model_version = model_version
        self.temperature = float(temperature)
        self.size = size
        self.transform = eval_transform(size)
        self.crop = transforms.Compose([transforms.Resize(int(size * 1.14)), transforms.CenterCrop(size)])
        self._features, self._head = split_model(self.model)

    def c1(self, image: bytes, image_sha256: str | None = None, heatmap: bool = True) -> dict:
        """Contract C1 (live form) for one encoded image."""
        image_sha256 = image_sha256 or hashlib.sha256(image).hexdigest()
        rgb = decode_rgb(image)  # EXIF orientation applied (DERM-28)
        x = self.transform(rgb).unsqueeze(0).to(self.device)

        with torch.enable_grad():
            fmap = self._features(x).detach().requires_grad_(heatmap)
            logits = self._head(fmap)
            scaled = logits.float() / self.temperature
            probs_t = torch.softmax(scaled, dim=1)[0]
            heat_b64 = self._gradcam(rgb, fmap, logits) if heatmap else None
            heat_class = CLASSES[int(logits.argmax(dim=1))] if heatmap else None
        gate = self.ood.check(rgb, pooled(fmap)) if self.ood is not None else \
            {"in_distribution": True, "ood_score": None, "ood_reason": None}

        probs = probs_t.detach().cpu().numpy().astype(float)
        probs = probs / probs.sum()
        p = {c: round(float(v), 6) for c, v in zip(CLASSES, probs)}
        entropy = float(-(np.clip(probs, 1e-12, 1) * np.log(np.clip(probs, 1e-12, 1))).sum() / np.log(len(CLASSES)))
        return {
            "image_id": f"sha256:{image_sha256}",
            "probs": p,
            "p_malignant": round(sum(p[c] for c in MALIGNANT), 4),
            "entropy": round(entropy, 4),
            "in_distribution": gate["in_distribution"],
            "ood_score": gate["ood_score"],
            "ood_reason": gate["ood_reason"],
            "heatmap_png_b64": heat_b64,
            "heatmap_class": heat_class,  # the class the Grad-CAM explains (R12)
            "model_version": self.model_version,
        }

    def feature_size(self) -> int:
        """Length of the feature vector the out-of-scope gate scores."""
        with torch.no_grad():
            return int(pooled(self._features(torch.zeros(1, 3, self.size, self.size, device=self.device))).shape[1])

    def _gradcam(self, rgb: Image.Image, fmap: torch.Tensor, logits: torch.Tensor) -> str:
        """Grad-CAM for the top class, overlaid on the centre crop the model saw."""
        top = int(logits.argmax(dim=1))
        self.model.zero_grad(set_to_none=True)
        grad = torch.autograd.grad(logits[0, top], fmap)[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * fmap).sum(dim=1))[0].detach().cpu().numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam
        crop = self.crop(rgb)
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR)
        overlay = colourise(np.asarray(cam_img, dtype=float) / 255.0)
        blended = (0.55 * np.asarray(crop, dtype=float) + 0.45 * overlay).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def load_for_inference(checkpoint: str | Path, device: str | None = None,
                       model_version: str | None = None, ood: str | Path | None = None) -> Predictor:
    """Load a best.pt written by perception/train.py and return a ready Predictor.

    Fails at once (at server start) on a missing file, a wrong class order or weights that do not fit
    the architecture, so a bad checkpoint never reaches a case. `ood`: an OodGate .npz from fit_ood.
    """
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    if list(ckpt.get("classes", CLASSES)) != CLASSES:
        raise ValueError(f"checkpoint class order {ckpt.get('classes')} differs from {CLASSES} (Ground rule 4)")
    backbone = ckpt.get("backbone", "resnet18")
    args = ckpt.get("args", {})
    model = build_model(backbone, dropout=float(args.get("dropout", 0.0)), pretrained=False)
    model.load_state_dict(ckpt["model"])
    version = model_version or ckpt.get("model_version") or f"cnn-{backbone}-v1"
    gate = None
    if ood is not None:
        from perception.ood import OodGate
        gate = OodGate.load(ood)  # raises on a corrupted or incomplete file
    return Predictor(model, version, temperature=float(ckpt.get("temperature", 1.0)),
                     size=int(args.get("size", 224)), device=device, ood=gate)
