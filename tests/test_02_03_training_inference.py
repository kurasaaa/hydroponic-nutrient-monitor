"""Test 2 - CNN training; Test 3 - CNN inference, confidence threshold, model errors."""
import numpy as np
import pytest
from PIL import Image

from src.inference.predictor import UNCERTAIN, Predictor
from src.training.evaluate import compute_metrics
from src.training.model import ModelLoadError, build_model, load_checkpoint
from src.utils.config import get_device


@pytest.mark.parametrize("arch", ["mobilenet_v3_small", "efficientnet_b0", "resnet18"])
def test_architectures_have_two_outputs(arch):
    import torch

    m = build_model(arch, 2, pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(1, 3, 64, 64)).shape == (1, 2)


def test_training_saves_loadable_checkpoint(tiny_model):
    assert tiny_model.exists()
    model, meta = load_checkpoint(tiny_model)
    assert meta["classes"] == ["CONTROL", "NITROGEN_WITHHELD"]
    assert "best_epoch" in meta


def test_predictor_outputs_probabilities(tiny_model, synthetic_dir):
    pred = Predictor(tiny_model, 0.7)
    img = next((synthetic_dir / "CONTROL").glob("*.jpg"))
    for source in (img, Image.open(img), np.array(Image.open(img))[:, :, ::-1]):  # path, PIL, BGR array
        p = pred.predict(source)
        assert abs(p.probability_control + p.probability_nitrogen_withheld - 1) < 1e-5
        assert p.confidence == max(p.probability_control, p.probability_nitrogen_withheld)
        assert p.predicted_class in ("CONTROL", "NITROGEN_WITHHELD", UNCERTAIN)


def test_uncertain_below_threshold(tiny_model):
    pred = Predictor(tiny_model, 0.70)
    low = pred.from_probs([0.45, 0.55])
    assert low.predicted_class == UNCERTAIN and low.top_class == "NITROGEN_WITHHELD"
    high = pred.from_probs([0.13, 0.87])
    assert high.predicted_class == "NITROGEN_WITHHELD" and abs(high.confidence - 0.87) < 1e-9
    assert "CNN classification result" in high.display_text()


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelLoadError, match="Run train_model.py first"):
        load_checkpoint(tmp_path / "nope.pt")


def test_corrupt_model_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"garbage")
    with pytest.raises(ModelLoadError):
        load_checkpoint(bad)


def test_cpu_device_always_available():
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in ("cpu", "cuda")


def test_metrics_include_required_fields():
    y = np.array([0, 0, 1, 1, 1])
    probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7], [0.6, 0.4]])
    m = compute_metrics(y, probs)
    for k in ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc",
              "per_class", "confusion_matrix", "n_per_class"):
        assert k in m
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert m["n_per_class"] == {"CONTROL": 2, "NITROGEN_WITHHELD": 3}
