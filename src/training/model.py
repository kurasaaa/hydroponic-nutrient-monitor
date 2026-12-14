"""CNN construction and checkpoint I/O.

Default architecture: MobileNetV3-Small with ImageNet transfer learning.
Reasons (CLAUDE.md §6): ~1.5 M parameters, fast CPU inference on a normal laptop
(tens of ms per image), and transfer learning suits a small local dataset.
EfficientNet-B0 and ResNet18 are available through config for comparison.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

SUPPORTED = ("mobilenet_v3_small", "efficientnet_b0", "resnet18")


class ModelLoadError(Exception):
    pass


def build_model(architecture: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    from torchvision import models

    arch = architecture.lower()
    if arch not in SUPPORTED:
        raise ValueError(f"Unsupported architecture {architecture!r}; choose one of {SUPPORTED}")

    weights = None
    if pretrained:
        weights = {
            "mobilenet_v3_small": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
            "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
            "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
        }[arch]
    try:
        model = getattr(models, arch)(weights=weights)
    except Exception as exc:  # no internet on first run, corrupt cache, ...
        if weights is None:
            raise
        print(f"WARNING: could not load ImageNet weights ({type(exc).__name__}: {exc}).\n"
              "         Training from random initialisation instead — expect lower accuracy.")
        model = getattr(models, arch)(weights=None)

    if arch == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return model


def save_checkpoint(path: Path, model: nn.Module, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": model.state_dict(), "meta": meta}, tmp)
    tmp.replace(path)  # atomic: a crash never leaves a half-written model


def load_checkpoint(path: Path, device="cpu") -> tuple[nn.Module, dict]:
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Model file not found: {path}\nRun train_model.py first.")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        meta = ckpt["meta"]
        model = build_model(meta["architecture"], len(meta["classes"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
    except Exception as exc:
        raise ModelLoadError(f"Model file {path} could not be loaded ({type(exc).__name__}: {exc}).\n"
                             "Re-run train_model.py.") from exc
    model.to(device).eval()
    return model, meta
