"""Configuration loading, path resolution, device selection and seeding."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class ConfigError(Exception):
    """Raised when the configuration file is missing or invalid."""


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load the YAML config. Raises ConfigError with a clear message on failure."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file {cfg_path} is not valid YAML: {exc}") from exc
    _validate(cfg, cfg_path)
    return cfg


def _validate(cfg: dict, cfg_path: Path) -> None:
    required = ["camera", "model", "training", "serial", "experiment", "sensors"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ConfigError(f"Config {cfg_path} is missing sections: {', '.join(missing)}")
    classes = cfg["experiment"].get("classes", [])
    if list(classes) != ["CONTROL", "NITROGEN_WITHHELD"]:
        raise ConfigError(
            "experiment.classes must be exactly [CONTROL, NITROGEN_WITHHELD] "
            "(CLAUDE.md §2 fixes the two study classes)."
        )
    thr = cfg["model"].get("confidence_threshold", 0.7)
    if not 0.5 <= float(thr) <= 1.0:
        raise ConfigError("model.confidence_threshold must be between 0.5 and 1.0 for a 2-class model")


def resolve_path(p: str | os.PathLike) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def override(cfg: dict, **updates: Any) -> dict:
    """Return a deep copy of cfg with dotted-key overrides, e.g. override(cfg, **{'training.epochs': 2})."""
    new = copy.deepcopy(cfg)
    for dotted, value in updates.items():
        if value is None:
            continue
        node = new
        keys = dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return new


def get_device(preference: str = "auto"):
    """Pick 'cuda' when available (and allowed), else 'cpu'."""
    import torch

    preference = (preference or "auto").lower()
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if preference == "cuda":
        print("WARNING: CUDA requested but no compatible GPU found. Using CPU.")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
