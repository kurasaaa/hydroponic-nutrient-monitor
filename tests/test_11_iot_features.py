"""Leaf metrics, Telegram de-duplication, dashboard API, time-lapse, capture request, NPK model."""
import csv
from datetime import datetime

import cv2
import numpy as np
import pytest

from src.preprocessing.leaf_metrics import leaf_metrics
from src.notify.telegram import TelegramNotifier


def test_leaf_metrics_green_on_black():
    img = np.zeros((100, 100, 3), np.uint8)
    img[25:75, 25:75] = (40, 180, 50)                    # BGR green square = 25 % of image
    m = leaf_metrics(img)
    assert m["canopy_fraction"] == pytest.approx(0.25, abs=0.02)
    assert m["greenness_exg"] > 0.3
    yellow = img.copy()
    yellow[25:75, 25:75] = (40, 190, 200)                # yellowing leaf -> lower hue, lower ExG
    y = leaf_metrics(yellow)
    assert y["mean_hue"] < m["mean_hue"] and y["greenness_exg"] < m["greenness_exg"]
    assert leaf_metrics(np.zeros((10, 10, 3), np.uint8))["canopy_fraction"] == 0.0
    assert leaf_metrics(None)["canopy_fraction"] is None


def test_telegram_due_dedup_and_cooldown():
    n = TelegramNotifier("t", "c", min_repeat_minutes=30)
    assert n.due(["WATER LEVEL LOW (9.0 cm < 10 cm)"], t=0) == ["WATER LEVEL LOW (9.0 cm < 10 cm)"]
    assert n.due(["WATER LEVEL LOW (8.9 cm < 10 cm)"], t=60) == []          # same warning, cooldown
    assert len(n.due(["WATER LEVEL LOW (8.0 cm < 10 cm)"], t=31 * 60)) == 1  # repeat after cooldown
    assert n.due([], t=32 * 60) == []                                        # cleared
    assert len(n.due(["WATER LEVEL LOW (9 cm)"], t=33 * 60)) == 1             # new again


def test_telegram_from_config_needs_env(monkeypatch, cfg):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    off, _ = TelegramNotifier.from_config({**cfg, "alerts": {"telegram_enabled": False}})
    missing, msg = TelegramNotifier.from_config({**cfg, "alerts": {"telegram_enabled": True}})
    assert off is None and missing is None and "TELEGRAM_BOT_TOKEN" in msg


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_dashboard_api(tmp_path, cfg):
    from dashboard import create_app
    c = {**cfg, "sensors": {**cfg["sensors"], "log_file": str(tmp_path / "s" / "sensor_log.csv")},
         "logging": {**cfg["logging"], "inference_log": str(tmp_path / "i" / "inference_log.csv")},
         "water_level": {"low_threshold_cm": 10}}
    ts = datetime.now().replace(microsecond=0).isoformat()
    _write_csv(tmp_path / "s" / "sensor_log.csv", [
        {"timestamp": ts, "water_temp_c": "24.5", "air_temp_c": "27", "humidity_pct": "70", "pressure_hpa": "1008",
         "ph": "NaN", "tds_ppm": "600", "water_level_cm": "8", "pump_state": "", "source": "simulated"}])
    img = tmp_path / "i" / "images" / "INF_20261109_101500.jpg"
    img.parent.mkdir(parents=True)
    cv2.imwrite(str(img), np.zeros((8, 8, 3), np.uint8))
    _write_csv(tmp_path / "i" / "inference_log.csv", [{"timestamp": ts, "predicted_class": "CONTROL",
                                                         "image_path": str(img), "npk_class": "FULLY_NUTRITIONAL"}])
    client = create_app(c).test_client()
    r = client.get("/api/latest").get_json()
    assert r["values"]["water_level_cm"] == 8 and r["values"]["ph"] is None
    assert any("WATER LEVEL LOW" in w for w in r["warnings"])
    assert r["inference"]["npk_class"] == "FULLY_NUTRITIONAL"
    assert client.get("/api/sensors").get_json()[0]["tds_ppm"] == 600
    assert client.get("/image/latest").status_code == 200
    assert client.get("/image/..%2F..%2Fsecret.txt").status_code == 404
    assert client.post("/api/capture").get_json()["ok"]
    assert (tmp_path / "i" / "capture_request").exists()
    assert client.get("/").status_code == 200
    assert client.post("/api/pump", json={"cmd": "run 10"}).get_json()["ok"]
    assert (tmp_path / "i" / "pump_request").read_text() == "PUMP RUN 10"
    for bad in ("RUN 0", "RUN 5000", "TEST", "RESET\nINFO", ""):
        assert client.post("/api/pump", json={"cmd": bad}).status_code == 400


def test_pump_request_forwarded_and_running_state(tmp_path):
    from types import SimpleNamespace
    from src.inference.monitor import Monitor
    from src.sensors.packet import parse_packet
    sent = []
    m = SimpleNamespace(pump_request=tmp_path / "pump_request",
                        sensors=SimpleNamespace(source=SimpleNamespace(write_line=lambda c: sent.append(c) or True)))
    m.pump_request.write_text("PUMP STOP")
    Monitor._handle_pump_request(m)
    m.pump_request.write_text("INFO")          # not a pump command: never forwarded
    Monitor._handle_pump_request(m)
    assert sent == ["PUMP STOP"] and not m.pump_request.exists()
    reading, _ = parse_packet('{"water_level_cm": 12, "pump": "manual", "pump_on": true}', "real")
    assert reading.pump_state == "running"


def test_timelapse_select():
    from pathlib import Path

    from make_timelapse import photo_time, select
    assert photo_time(Path("INF_20261109_101500.jpg")) == datetime(2026, 11, 9, 10, 15)
    assert photo_time(Path("CTRL_W02_P03_20260929_193501.jpg")) == datetime(2026, 9, 29, 19, 35, 1)
    files = [Path(f"INF_20261109_10{m:02d}00.jpg") for m in range(0, 60, 10)]
    assert len(select(files, every_minutes=30)) == 2


def test_monitor_capture_request_and_leaf_columns(tmp_path, cfg, synthetic_dir):
    import pandas as pd

    from src.inference.monitor import Monitor
    from src.utils.camera import ImageFileSource
    images = sorted((synthetic_dir / "CONTROL").glob("*.jpg"))[:2]
    mon = Monitor(cfg, ImageFileSource(images), None, None, show_window=False, log_path=tmp_path / "i.csv")
    mon.capture_request.write_text("x")
    mon.run(interval_seconds=None, duration_seconds=2, classify_immediately=False)  # only the request triggers
    df = pd.read_csv(tmp_path / "i.csv")
    assert len(df) == 1 and not mon.capture_request.exists()
    assert {"canopy_fraction", "greenness_exg", "npk_class"} <= set(df.columns)


def test_npk_model_if_trained(cfg, synthetic_dir):
    from src.inference.npk_predictor import load_npk_predictor
    npk, msg = load_npk_predictor(cfg)
    if npk is None:
        pytest.skip(msg)
    frame = cv2.imread(str(sorted((synthetic_dir / "CONTROL").glob("*.jpg"))[0]))
    p = npk.predict(frame)
    assert len(p.probabilities) == 4 and sum(p.probabilities.values()) == pytest.approx(1, abs=0.01)
