"""Background sensor acquisition + continuous CSV logging (CLAUDE.md §12).

SensorManager runs a daemon thread that reads lines from a source (ESP32 serial or mock),
parses them, logs every valid reading to logs/sensors/sensor_log.csv with source=real/simulated,
and keeps a rolling buffer for image synchronisation.
"""
from __future__ import annotations

import collections
import threading
import time
from datetime import datetime
from pathlib import Path

from src.logging_utils.csv_logger import CsvLogger
from src.sensors.mock import MockSensorSource
from src.sensors.packet import SENSOR_LOG_COLUMNS, SensorReading, parse_packet
from src.sensors.serial_source import SerialSensorSource, choose_port
from src.sensors.sync import closest_reading


class SensorManager:
    def __init__(self, source, log_path: str | Path | None, ranges: dict | None = None,
                 buffer_size: int = 2000, max_sync_gap_seconds: float | None = 30):
        self.source = source
        self.ranges = {k: tuple(v) for k, v in (ranges or {}).items()} or None
        self.logger = CsvLogger(log_path, SENSOR_LOG_COLUMNS) if log_path else None
        self.buffer: collections.deque[SensorReading] = collections.deque(maxlen=buffer_size)
        self.max_gap = max_sync_gap_seconds
        self.rejected = 0
        self.last_reject_reason: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def source_label(self) -> str:
        return self.source.source  # "real" | "simulated"

    def start(self) -> "SensorManager":
        self._thread = threading.Thread(target=self._loop, name="sensor-reader", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.source.close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = self.source.read_line(timeout=1.0)
            except Exception as exc:  # a source bug must never kill the app
                self.last_reject_reason = f"source error: {exc}"
                time.sleep(1)
                continue
            if line is not None:
                self.ingest_line(line)

    def ingest_line(self, line: str, received_at: datetime | None = None) -> SensorReading | None:
        reading, reason = parse_packet(line, self.source_label, self.ranges, received_at)
        if reading is None:
            if "'ack'" in (reason or ""):
                print(f"ESP32: {line.strip()}")   # reply to a pump command - not a reading
                return None
            if reason not in ("empty line",):
                self.rejected += 1
                self.last_reject_reason = reason
            return None
        with self._lock:
            self.buffer.append(reading)
        if self.logger:
            self.logger.log(reading.as_log_row())
        return reading

    def latest(self) -> SensorReading | None:
        with self._lock:
            return self.buffer[-1] if self.buffer else None

    def closest(self, ts: datetime) -> tuple[SensorReading | None, float | None]:
        with self._lock:
            snapshot = list(self.buffer)
        return closest_reading(snapshot, ts, self.max_gap)

    def status(self) -> str:
        latest = self.latest()
        age = f"{(datetime.now() - latest.timestamp).total_seconds():.0f}s ago" if latest else "no data yet"
        return f"{self.source.describe()} | last reading {age} | rejected packets: {self.rejected}"


def create_sensor_manager(cfg: dict, project_root: Path, mock: bool = False, interactive: bool = False,
                          log: bool = True, seed: int | None = None) -> SensorManager:
    """Connect to the ESP32 or fall back to SIMULATED mock sensors with a clear warning."""
    s, ser = cfg["sensors"], cfg["serial"]
    source = None
    if not mock:
        port = choose_port(ser.get("port", "AUTO"), interactive=interactive)
        if port:
            src = SerialSensorSource(port, ser["baudrate"], ser.get("timeout_seconds", 1.0),
                                     ser.get("reconnect_interval_seconds", 5))
            if src.is_connected():
                print(f"ESP32 serial connected: {port} @ {ser['baudrate']} baud")
                source = src
            else:
                print(f"WARNING: could not open {port}: {src.last_error}")
        if source is None:
            print("WARNING: ESP32 not detected.\nRunning in mock sensor mode (SIMULATED data).")
    if source is None:
        source = MockSensorSource(s.get("mock_interval_seconds", 2.0), seed=seed)
    log_path = project_root / s["log_file"] if log else None
    return SensorManager(source, log_path, s.get("valid_ranges"),
                         max_sync_gap_seconds=s.get("max_sync_gap_seconds", 30))
