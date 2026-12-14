"""Secondary 4-class NPK classifier (YOLO11n-cls, Raspberry Pi friendly).

Trained on public FNNPK images only (scripts/train_yolo_npk.py). Its output is a
"predicted nutrient class" for demonstration, NOT the study result and NOT a diagnosis.
Loads best_ncnn_model/ when present (fastest on a Pi), else best.pt.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

UNCERTAIN = "UNCERTAIN"


@dataclass
class NpkPrediction:
    predicted_class: str            # one of the 4 classes, or UNCERTAIN
    top_class: str
    confidence: float
    probabilities: dict             # class -> probability


class NpkPredictor:
    def __init__(self, model_path: str | Path, threshold: float = 0.6, image_size: int = 224):
        from ultralytics import YOLO  # imported lazily: optional dependency
        path = Path(model_path)
        ncnn = path.with_name(f"{path.stem}_ncnn_model")
        self.model_path = ncnn if ncnn.is_dir() else path
        if not self.model_path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python scripts/train_yolo_npk.py")
        self.model = YOLO(str(self.model_path), task="classify")
        self.threshold, self.image_size = float(threshold), image_size

    def predict(self, bgr) -> NpkPrediction:
        """bgr: OpenCV BGR frame (what ultralytics expects for arrays) or an image file path."""
        if bgr is None:  # ultralytics would silently fall back to its demo images
            raise ValueError("no image")
        res = self.model.predict(bgr, imgsz=self.image_size, verbose=False)[0]
        probs = res.probs.data.tolist()
        names = [res.names[i] for i in range(len(probs))]
        i = max(range(len(probs)), key=probs.__getitem__)
        return NpkPrediction(names[i] if probs[i] >= self.threshold else UNCERTAIN, names[i], float(probs[i]),
                             {n: round(float(p), 4) for n, p in zip(names, probs)})


def load_npk_predictor(cfg: dict):
    """Return (predictor | None, message). Never raises."""
    from src.utils.config import resolve_path
    y = cfg.get("yolo_npk", {})
    if not y.get("enabled"):
        return None, "NPK model disabled (yolo_npk.enabled: false)."
    try:
        p = NpkPredictor(resolve_path(y["model_path"]), y.get("confidence_threshold", 0.6), y.get("image_size", 224))
    except Exception as exc:  # missing file, ultralytics not installed, corrupt export
        return None, f"WARNING: NPK model not loaded ({exc})."
    return p, f"NPK model loaded: {p.model_path}"
