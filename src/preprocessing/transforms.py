"""Image preprocessing (CLAUDE.md §18).

Evaluation / inference:   resize -> RGB -> tensor -> ImageNet normalisation
Training adds only physically plausible augmentation: small rotation, translation,
mild scale change, mild brightness change and horizontal flip. No hue/saturation
changes — colour is the main visual signal of nitrogen stress (leaf yellowing), so
altering it could artificially create or remove the effect being studied.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def eval_transform(image_size: int):
    from torchvision import transforms as T

    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(image_size: int, aug: dict):
    from torchvision import transforms as T

    ops = [
        T.Resize((image_size, image_size)),
        T.RandomAffine(
            degrees=aug.get("rotation_degrees", 10),
            translate=(aug.get("translate_fraction", 0.05),) * 2,
            scale=(aug.get("scale_min", 0.95), aug.get("scale_max", 1.05)),
        ),
    ]
    if aug.get("horizontal_flip", True):
        ops.append(T.RandomHorizontalFlip())
    if aug.get("brightness", 0):
        ops.append(T.ColorJitter(brightness=aug["brightness"]))
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


def to_pil_rgb(image) -> Image.Image:
    """Accept a PIL image, a path, or an OpenCV BGR ndarray and return an RGB PIL image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")
        return Image.fromarray(image[:, :, ::-1].copy())  # BGR -> RGB
    with Image.open(image) as im:
        return im.convert("RGB")
