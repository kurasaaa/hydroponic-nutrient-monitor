"""Test 4 webcam capture, 5 mock sensor stream, 6 serial parser, 7 CSV logging, 8 timestamp sync."""
import csv
import json
import math
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.data.acquisition import capture_dataset_image
from src.data.metadata import METADATA_COLUMNS, metadata_logger
from src.logging_utils.csv_logger import CsvLogger
from src.sensors.alerts import PUMP_FAILED, PUMP_RUNNING, environment_warnings
from src.sensors.manager import SensorManager
from src.sensors.mock import MockSensorSource
from src.sensors.packet import SENSOR_FIELDS, SENSOR_LOG_COLUMNS, SensorReading, parse_packet
from src.sensors.sync import closest_reading
from src.utils.camera import Camera, list_cameras

# Exactly what firmware/esp32_hydroponic sendSensorPacket() prints.
FIRMWARE_LINE = ('{"type":"reading","uptime_ms":12345,"seq":6,"water_temp_c":24.81,"air_temp_c":27.10,'
                 '"humidity_pct":71.20,"pressure_hpa":1008.40,"ph":6.10,"tds_ppm":612.0,'
                 '"water_level_cm":14.20,"ph_voltage":2.512,"tds_voltage":0.845,"errors":[]}')


# ------------------------------------------------------------------ Test 6: serial parser
def test_parser_accepts_firmware_packet():
    r, err = parse_packet(FIRMWARE_LINE)
    assert err is None and r.source == "real"
    assert r.values["water_temp_c"] == 24.81 and r.values["tds_ppm"] == 612.0
    assert set(r.values) == set(SENSOR_FIELDS)


def test_parser_accepts_claude_md_example_and_bytes():
    line = json.dumps({"timestamp": "2026-09-29T19:30:15", "water_temp_c": 24.8, "air_temp_c": 27.1,
                       "humidity_pct": 71.2, "pressure_hpa": 1008.4, "ph": 6.1,
                       "tds_ppm": 612, "water_level_cm": 14.2})
    r, err = parse_packet(line.encode() + b"\r\n")
    assert err is None and r.device_timestamp == "2026-09-29T19:30:15"


@pytest.mark.parametrize("line", ["", "   ", "garbage", '{"water_temp_c": 24', "[1,2,3]", '{"foo": 1}',
                                  '{"type":"boot","firmware":"1.0.0"}', '{"type":"info"}', "\x00\xff{"])
def test_parser_rejects_malformed_without_crashing(line):
    r, err = parse_packet(line)
    assert r is None and err


def test_null_and_out_of_range_become_nan():
    r, _ = parse_packet('{"water_temp_c": null, "ph": 19.5, "humidity_pct": "abc", "light_lux": 100}')
    assert math.isnan(r.values["water_temp_c"])        # disabled/failed sensor
    assert math.isnan(r.values["ph"]) and "ph" in r.invalid_fields
    assert math.isnan(r.values["humidity_pct"]) and "humidity_pct" in r.invalid_fields
    assert "light_lux" not in r.values                 # BH1750 removed: stray field ignored
    assert math.isnan(r.values["tds_ppm"])              # absent field -> NaN, never invented


# ------------------------------------------------------------------ Test 5: mock sensor stream
def test_mock_stream_is_parseable_and_labelled_simulated():
    src = MockSensorSource(interval_seconds=0, seed=1)
    for _ in range(50):
        r, err = parse_packet(src.make_line(), source=src.source)
        assert err is None and r.source == "simulated"
        assert 5.5 < r.values["ph"] < 6.5 and 20 < r.values["water_temp_c"] < 30
    assert "SIMULATED" in src.describe()


def test_sensor_manager_thread_collects_and_logs(tmp_path):
    log = tmp_path / "sensor_log.csv"
    mgr = SensorManager(MockSensorSource(interval_seconds=0.05, seed=2, malformed_rate=0.2), log).start()
    time.sleep(1.0)
    mgr.stop()
    assert len(mgr.buffer) >= 5 and mgr.rejected >= 1    # corrupted lines rejected, not crashed
    df = pd.read_csv(log)
    assert list(df.columns) == SENSOR_LOG_COLUMNS
    assert (df["source"] == "simulated").all() and len(df) == len(mgr.buffer)


def test_mock_sensor_failures_are_nan_not_fake():
    src = MockSensorSource(interval_seconds=0, seed=3, failure_rate=1.0)
    r, err = parse_packet(src.make_line(), source="simulated")
    assert r is None or all(math.isnan(v) for v in r.values.values())


# ------------------------------------------------------------------ Test 7: CSV logging
def test_csv_logger_header_and_nan(tmp_path):
    log = CsvLogger(tmp_path / "x.csv", ["a", "b", "c"])
    log.log({"a": 1.5, "b": float("nan")})
    log.log({"a": 2, "b": None, "c": "z"})
    rows = list(csv.reader(open(tmp_path / "x.csv", encoding="utf-8")))
    assert rows == [["a", "b", "c"], ["1.5", "NaN", "NaN"], ["2", "NaN", "z"]]


def test_csv_logger_survives_locked_file(tmp_path, monkeypatch):
    import builtins

    path = tmp_path / "locked.csv"
    log = CsvLogger(path, ["a"])
    real_open = builtins.open

    def locked_open(file, mode="r", *a, **k):
        if str(file) == str(path) and "a" in mode:
            raise PermissionError("locked by Excel")
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", locked_open)
    for i in range(25):                                 # never raises
        log.log({"a": i})
    monkeypatch.setattr(builtins, "open", real_open)
    assert log.fallback_path is not None and log.fallback_path.exists()
    df = pd.read_csv(log.fallback_path)
    assert df["a"].tolist() == list(range(25))          # nothing lost


def test_csv_logger_does_not_corrupt_file_with_other_header(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("old,header\n1,2\n", encoding="utf-8")
    log = CsvLogger(p, ["a"])
    log.log({"a": 1})
    assert p.read_text(encoding="utf-8") == "old,header\n1,2\n"
    assert log.path != p


# ------------------------------------------------------------------ Test 8: timestamp sync
def _reading(ts, **vals):
    values = {k: float("nan") for k in SENSOR_FIELDS}
    values.update(vals)
    return SensorReading(ts, values, "simulated")


def test_closest_reading_by_timestamp():
    t = datetime(2026, 9, 29, 12, 0, 0)
    rs = [_reading(t - timedelta(seconds=10), ph=6.0), _reading(t + timedelta(seconds=3), ph=6.1),
          _reading(t - timedelta(seconds=1))]  # closest but all-NaN -> ignored
    r, diff = closest_reading(rs, t, 30)
    assert r.values["ph"] == 6.1 and diff == -3.0


def test_closest_reading_respects_max_gap():
    t = datetime(2026, 9, 29, 12, 0, 0)
    r, diff = closest_reading([_reading(t - timedelta(seconds=100), ph=6.0)], t, 30)
    assert r is None and diff is None


# ------------------------------------------------------------------ Test 4: webcam capture
def test_capture_saves_image_and_metadata(tmp_path, cfg):
    frame = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    mgr = SensorManager(MockSensorSource(0), None)
    mgr.ingest_line(MockSensorSource(0, seed=5).make_line())
    meta_log = metadata_logger(tmp_path / "meta.csv")
    results = [capture_dataset_image(frame, treatment="NITROGEN_WITHHELD", week=3, plant=2, sensors=mgr,
                                     cfg=cfg, raw_root=tmp_path / "raw", metadata_log=meta_log)
               for _ in range(2)]
    assert all(r.ok for r in results)
    assert results[0].path != results[1].path                       # never overwrites
    assert results[0].path.parent.name == "nitrogen_withheld"
    assert results[0].path.name.startswith("NDEF_W03_P02_")
    df = pd.read_csv(tmp_path / "meta.csv")
    assert list(df.columns) == METADATA_COLUMNS and len(df) == 2
    row = df.iloc[0]
    assert row["sensor_source"] == "simulated" and "SIMULATED" in row["notes"]
    assert row["plant_id"] == "NDEF_P02" and not math.isnan(row["pH"])
    assert abs(row["timestamp_difference_seconds"]) < 5


def test_capture_without_sensor_records_nan(tmp_path, cfg):
    frame = np.zeros((50, 50, 3), np.uint8)
    res = capture_dataset_image(frame, treatment="CONTROL", week=1, plant=1, sensors=None, cfg=cfg,
                                raw_root=tmp_path, metadata_log=metadata_logger(tmp_path / "m.csv"))
    assert res.ok and res.metadata["sensor_source"] == "none"
    assert math.isnan(res.metadata["pH"])


def test_capture_without_frame_fails_gracefully(tmp_path, cfg):
    res = capture_dataset_image(None, treatment="CONTROL", week=1, plant=1, sensors=None, cfg=cfg,
                                raw_root=tmp_path, metadata_log=metadata_logger(tmp_path / "m.csv"))
    assert not res.ok and "NOT saved" in res.message


def test_unavailable_camera_does_not_crash():
    cam = Camera(index=97, retries=1)
    assert cam.open() is False and cam.error
    assert cam.read() is None


@pytest.mark.skipif(not list_cameras(2), reason="REQUIRES PHYSICAL HARDWARE: no webcam detected")
def test_real_webcam_frame(cfg):
    with Camera(list_cameras(2)[0], 640, 480) as cam:
        frame = cam.grab_fresh()
    assert frame is not None and frame.ndim == 3


# ------------------------------------------------------------------ alerts
def test_water_level_alerts():
    c = {"water_level": {"low_threshold_cm": 10}}
    w = environment_warnings({"water_level_cm": 8.0}, c)
    assert len(w) == 1 and "WATER LEVEL LOW" in w[0]
    assert environment_warnings({"water_level_cm": 12.0}, c) == []
    assert environment_warnings({"water_level_cm": float("nan")}, c) == []


# ------------------------------------------------------------------ top-up pump (firmware 1.1.0)
def test_parser_reads_pump_state_and_logs_it():
    line = FIRMWARE_LINE.replace('"errors":[]', '"pump":"filling","pump_on":true,"errors":[]')
    r, err = parse_packet(line)
    assert err is None and r.pump_state == "filling"
    row = r.as_log_row()
    assert list(row) == SENSOR_LOG_COLUMNS and row["pump_state"] == "filling"
    fault = FIRMWARE_LINE.replace('"errors":[]', '"pump":"fault","pump_on":false,"pump_fault":"max_run_time","errors":[]')
    assert parse_packet(fault)[0].pump_state == "fault:max_run_time"
    assert parse_packet(FIRMWARE_LINE)[0].pump_state == ""      # old firmware: no pump field


def test_pump_warnings():
    c = {"water_level": {"low_threshold_cm": None}}
    assert environment_warnings({"water_level_cm": 12.0}, c, "idle") == []
    assert PUMP_RUNNING in environment_warnings({"water_level_cm": 12.0}, c, "filling")[0]
    w = environment_warnings({"water_level_cm": 12.0}, c, "fault:max_run_time")
    assert PUMP_FAILED in w[0] and "max_run_time" in w[0]


def test_gui_available_headless_linux(monkeypatch):
    from src.utils import display
    monkeypatch.setattr(display.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert display.gui_available() is False
    monkeypatch.setenv("DISPLAY", ":0")
    assert display.gui_available() is True
