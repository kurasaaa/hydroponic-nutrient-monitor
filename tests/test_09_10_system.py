"""Test 9 - real-time inference with mock sensors; Test 10 - full end-to-end simulation."""
import json
import subprocess
import sys
import time

import pandas as pd
import pytest

from src.inference.monitor import INFERENCE_COLUMNS, Monitor
from src.inference.predictor import Predictor
from src.sensors.manager import SensorManager
from src.sensors.mock import MockSensorSource
from src.utils.camera import ImageFileSource
from src.utils.config import ConfigError, load_config, override

from conftest import ROOT, make_images

PY = sys.executable


def test_realtime_inference_with_mock_sensors(tmp_path, cfg, tiny_model, synthetic_dir):
    images = sorted((synthetic_dir / "CONTROL").glob("*.jpg"))[:3]
    sensors = SensorManager(MockSensorSource(0.05, seed=1), tmp_path / "sensors.csv").start()
    time.sleep(0.3)
    mon = Monitor(cfg, ImageFileSource(images), sensors, Predictor(tiny_model, 0.7), model_path=str(tiny_model),
                  show_window=False, log_path=tmp_path / "inference.csv")
    records = mon.run(interval_seconds=0.1, max_classifications=3)
    sensors.stop()
    assert len(records) == 3
    df = pd.read_csv(tmp_path / "inference.csv")
    assert list(df.columns) == INFERENCE_COLUMNS and len(df) == 3
    assert (df["sensor_source"] == "simulated").all()
    assert df["ph"].notna().all() and df["confidence"].between(0.5, 1).all()
    assert (df["control_probability"] + df["nitrogen_withheld_probability"]).round(3).eq(1).all()
    assert all((tmp_path / "images").glob("INF_*.jpg"))


def test_monitor_without_model_still_logs(tmp_path, cfg, synthetic_dir):
    images = sorted((synthetic_dir / "CONTROL").glob("*.jpg"))[:1]
    mon = Monitor(cfg, ImageFileSource(images), None, None, show_window=False, log_path=tmp_path / "i.csv")
    mon.run(interval_seconds=0.05, max_classifications=1)
    assert pd.read_csv(tmp_path / "i.csv")["predicted_class"].tolist() == ["NO_MODEL"]


def test_config_validation(tmp_path, cfg):
    bad = tmp_path / "bad.yaml"
    bad.write_text("camera: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")
    assert override(cfg, **{"training.epochs": 3})["training"]["epochs"] == 3
    assert "lighting" not in cfg  # BH1750 removed from this build


def run(script, *args, timeout=600):
    res = subprocess.run([PY, str(ROOT / "scripts" / script), *map(str, args)], capture_output=True,
                         text=True, timeout=timeout, cwd=ROOT)
    return res.returncode, res.stdout + res.stderr


@pytest.mark.slow
def test_end_to_end_simulation(tmp_path):
    """synthetic data -> train -> evaluate -> capture (mock sensors) -> run_system -> reports."""
    data = make_images(tmp_path / "e2e_data", per_class=15, plants=5)

    code, out = run("train_model.py", "--data-dir", data, "--epochs", 2, "--no-pretrained", "--batch-size", 8)
    assert code == 0, out
    assert "Test-set evaluation" in out and "group (plant_id)" in out
    run_dir = next(line.split("Run log:")[1].strip() for line in out.splitlines() if "Run log:" in line)
    model = ROOT / "models" / "custom" / "e2e_data" / "best_model.pt"
    assert model.exists()
    rep = json.loads(open(f"{run_dir}/reproducibility.json", encoding="utf-8").read())
    for k in ("python_version", "torch_version", "random_seed", "batch_size", "learning_rate", "split_counts"):
        assert k in rep

    code, out = run("evaluate_model.py", "--run", run_dir)
    assert code == 0, out
    assert "balanced_accuracy" in out

    images = sorted((data / "NITROGEN_WITHHELD").glob("*.jpg"))[:3]
    inf_log, sen_log = tmp_path / "inference.csv", tmp_path / "sensors.csv"
    code, out = run("run_system.py", "--mock-sensors", "--no-window", "--model", model, "--images", *images,
                    "--interval", 1, "--duration", 4, "--inference-log", inf_log, "--sensor-log", sen_log)
    assert code == 0, out
    assert "SIMULATED" in out
    inf = pd.read_csv(inf_log)
    assert len(inf) >= 2 and (inf["sensor_source"] == "simulated").all()
    sen = pd.read_csv(sen_log)
    assert len(sen) >= 1 and (sen["source"] == "simulated").all()

    code, out = run("run_inference.py", "--model", model, "--image", images[0], "--no-sensors",
                    "--log", tmp_path / "single.csv")
    assert code == 0, out
    assert "CNN classification result" in out

    code, out = run("analyze_sensors.py", "--log", sen_log, "--out-dir", tmp_path / "figs")
    assert code == 0, out
    assert (tmp_path / "figs" / "sensor_trends.png").exists()

    # Dataset checker on a scripted capture session is covered with a synthetic Phase-2 folder
    p2 = tmp_path / "phase2"
    for cls, sub in (("CONTROL", "control"), ("NITROGEN_WITHHELD", "nitrogen_withheld")):
        (p2 / "raw" / sub).mkdir(parents=True)
        for f in sorted((data / cls).glob("*.jpg")):
            (p2 / "raw" / sub / f.name).write_bytes(f.read_bytes())
    code, out = run("check_dataset.py", "--root", p2)
    assert code == 2, out                       # no metadata -> problems reported, no crash
    assert "Images with missing metadata: 30" in out

    import shutil
    shutil.rmtree(run_dir, ignore_errors=True)  # keep logs/training/ for real runs only
    shutil.rmtree(model.parent, ignore_errors=True)
    if not any(model.parent.parent.iterdir()):
        model.parent.parent.rmdir()


def test_missing_model_message(tmp_path):
    code, out = run("run_inference.py", "--model", tmp_path / "none.pt", "--no-sensors", "--image", "x.jpg")
    assert code == 1 and "Model file not found" in out and "Run train_model.py first" in out
