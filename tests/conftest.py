import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def make_images(root: Path, per_class: int = 12, plants: int = 4, size: int = 64) -> Path:
    """Tiny SYNTHETIC images with Phase-2-style names (so plant IDs exist)."""
    from datetime import datetime, timedelta

    from src.data.naming import build_image_id

    rng = np.random.default_rng(0)
    colours = {"CONTROL": (40, 120, 45), "NITROGEN_WITHHELD": (160, 170, 60)}
    t0 = datetime(2000, 1, 1, 12, 0, 0)
    for cls, col in colours.items():
        (root / cls).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = np.clip(np.array(col) + rng.normal(0, 15, (size, size, 3)), 0, 255).astype(np.uint8)
            iid = build_image_id(cls, 1, i % plants + 1, t0 + timedelta(minutes=i))
            Image.fromarray(arr).save(root / cls / f"{iid}.jpg")
    return root


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    return make_images(tmp_path_factory.mktemp("synthetic"))


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory, synthetic_dir, cfg):
    """A 1-epoch model trained on synthetic data (no ImageNet download)."""
    import copy

    from src.data.dataset import CLASSES, scan_class_folders, split_dataset
    from src.training.trainer import train
    from src.utils.config import set_seed

    c = copy.deepcopy(cfg)
    c["training"].update(epochs=1, batch_size=8)
    c["model"].update(pretrained=False, image_size=64)
    set_seed(0)
    df = scan_class_folders(synthetic_dir, {k: k for k in CLASSES})
    df, _ = split_dataset(df, 0.2, 0.2, 0)
    path = tmp_path_factory.mktemp("model") / "best_model.pt"
    import torch

    meta = {"architecture": c["model"]["architecture"], "classes": CLASSES, "image_size": 64}
    train(df, c, torch.device("cpu"), path, meta, log=lambda *_: None)
    return path
