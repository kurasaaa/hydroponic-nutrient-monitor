"""CNN inference with confidence threshold (CLAUDE.md §16, §23).

Outputs are CNN classification results (predicted treatment class), not a
biological diagnosis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from src.preprocessing.transforms import eval_transform, to_pil_rgb
from src.training.model import load_checkpoint

UNCERTAIN = "UNCERTAIN"


@dataclass
class Prediction:
    predicted_class: str          # CONTROL | NITROGEN_WITHHELD | UNCERTAIN
    top_class: str                # most probable class, even when UNCERTAIN
    confidence: float
    probability_control: float
    probability_nitrogen_withheld: float

    def as_dict(self) -> dict:
        return asdict(self)

    def display_text(self) -> str:
        return (f"CNN classification result: {self.predicted_class.replace('_', '-')}\n"
                f"Confidence: {self.confidence * 100:.1f} %\n\n"
                f"CONTROL: {self.probability_control:.2f}\n"
                f"NITROGEN_WITHHELD: {self.probability_nitrogen_withheld:.2f}")


class Predictor:
    def __init__(self, model_path: str | Path, confidence_threshold: float = 0.70, device="cpu"):
        self.model_path = Path(model_path)
        self.model, self.meta = load_checkpoint(self.model_path, device)
        self.device = device
        self.classes = self.meta["classes"]
        self.threshold = float(confidence_threshold)
        self.transform = eval_transform(self.meta["image_size"])

    @torch.no_grad()
    def predict(self, image) -> Prediction:
        """image: PIL image, file path, or OpenCV BGR frame."""
        x = self.transform(to_pil_rgb(image)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().tolist()
        return self.from_probs(probs)

    def from_probs(self, probs) -> Prediction:
        idx = max(range(len(probs)), key=lambda i: probs[i])
        conf = float(probs[idx])
        top = self.classes[idx]
        return Prediction(
            predicted_class=top if conf >= self.threshold else UNCERTAIN,
            top_class=top,
            confidence=conf,
            probability_control=float(probs[self.classes.index("CONTROL")]),
            probability_nitrogen_withheld=float(probs[self.classes.index("NITROGEN_WITHHELD")]),
        )
