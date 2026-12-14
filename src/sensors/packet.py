"""Sensor packet schema and JSON-Lines parser (CLAUDE.md §10).

One JSON object per line from the ESP32, e.g.
{"timestamp":"2026-09-29T19:30:15","water_temp_c":24.8,...,"water_level_cm":14.2}

The parser never raises: malformed lines return (None, reason).
Invalid / out-of-range values become NaN (never substituted).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime

from src.utils.timeutil import now, parse_iso, to_iso

SENSOR_FIELDS = [
    "water_temp_c",
    "air_temp_c",
    "humidity_pct",
    "pressure_hpa",
    "ph",
    "tds_ppm",
    "water_level_cm",
]

# pump_state: top-up pump status reported by the firmware (idle, filling, cooldown, fault:<why>, ...)
SENSOR_LOG_COLUMNS = ["timestamp", *SENSOR_FIELDS, "pump_state", "source"]

DEFAULT_RANGES = {
    "water_temp_c": (-10, 60), "air_temp_c": (-20, 60), "humidity_pct": (0, 100),
    "pressure_hpa": (800, 1100), "ph": (0, 14),
    "tds_ppm": (0, 5000), "water_level_cm": (0, 200),
}


@dataclass
class SensorReading:
    timestamp: datetime                      # PC receive time (used for synchronisation)
    values: dict[str, float]
    source: str                              # "real" | "simulated"
    device_timestamp: str | None = None      # ESP32's own timestamp/uptime, informational
    invalid_fields: list[str] = field(default_factory=list)
    pump_state: str = ""                     # "" when the packet has no pump field (old firmware / mock)

    def as_log_row(self) -> dict:
        return {"timestamp": to_iso(self.timestamp), **self.values, "pump_state": self.pump_state,
                "source": self.source}

    def valid_count(self) -> int:
        return sum(not math.isnan(v) for v in self.values.values())


def _to_float(v) -> float:
    if v is None or isinstance(v, bool):
        return math.nan
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def parse_packet(line: str | bytes, source: str = "real", ranges: dict | None = None,
                 received_at: datetime | None = None) -> tuple[SensorReading | None, str | None]:
    """Parse one JSON line. Returns (reading, None) or (None, reason)."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    text = line.strip()
    if not text:
        return None, "empty line"
    if not text.startswith("{"):
        return None, "not a JSON object (debug/boot message?)"
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"malformed JSON: {exc.msg}"
    if not isinstance(obj, dict):
        return None, "JSON is not an object"
    if obj.get("type") not in (None, "reading"):
        return None, f"non-reading message type {obj.get('type')!r}"
    if not any(k in obj for k in SENSOR_FIELDS):
        return None, "no sensor fields in packet"

    ranges = ranges or DEFAULT_RANGES
    values, invalid = {}, []
    for k in SENSOR_FIELDS:
        v = _to_float(obj.get(k))
        lo, hi = ranges.get(k, (-math.inf, math.inf))
        if not math.isnan(v) and not (lo <= v <= hi):
            invalid.append(k)
            v = math.nan
        elif k in obj and obj[k] is not None and math.isnan(v):
            invalid.append(k)
        values[k] = v

    ts = received_at or now()
    dev_ts = obj.get("timestamp")
    # The ESP32 has no RTC. If it sends a real ISO time (e.g. from NTP) we keep it for reference,
    # but synchronisation always uses the PC clock for consistency with image timestamps.
    if dev_ts is not None and parse_iso(dev_ts) is None:
        dev_ts = str(dev_ts)
    pump = obj.get("pump")
    pump = pump if isinstance(pump, str) else ""
    if pump == "fault" and isinstance(obj.get("pump_fault"), str):
        pump = f"fault:{obj['pump_fault']}"
    elif obj.get("pump_on") is True and pump in ("manual", "idle", "cooldown"):
        pump = "running"   # manual run / PUMP TEST from the dashboard
    return SensorReading(ts, values, source, str(dev_ts) if dev_ts is not None else None, invalid,
                         pump), None
