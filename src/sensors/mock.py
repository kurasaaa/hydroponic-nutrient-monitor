"""SIMULATED sensor source (CLAUDE.md §11).

Generates plausible-looking values for software testing only. Every reading is tagged
source="simulated" and must never be presented as a measurement.
"""
from __future__ import annotations

import json
import math
import random
import time

from src.sensors.packet import SENSOR_FIELDS
from src.utils.timeutil import now, to_iso

SIMULATED = "SIMULATED"

BASELINE = {
    "water_temp_c": 24.5, "air_temp_c": 27.0, "humidity_pct": 70.0, "pressure_hpa": 1008.0,
    "ph": 6.0, "tds_ppm": 600.0, "water_level_cm": 15.0,
}
NOISE = {
    "water_temp_c": 0.1, "air_temp_c": 0.2, "humidity_pct": 0.8, "pressure_hpa": 0.3,
    "ph": 0.03, "tds_ppm": 4.0, "water_level_cm": 0.05,
}


class MockSensorSource:
    """Produces JSON lines exactly like the ESP32 firmware, so the real parser is exercised."""

    source = "simulated"

    def __init__(self, interval_seconds: float = 2.0, seed: int | None = None,
                 failure_rate: float = 0.0, malformed_rate: float = 0.0):
        self.interval = interval_seconds
        self.rng = random.Random(seed)
        self.failure_rate = failure_rate          # probability a field reads as null (sensor fault)
        self.malformed_rate = malformed_rate      # probability of a corrupted line (serial noise)
        self._t0 = time.time()
        self._level = BASELINE["water_level_cm"]
        self._last = 0.0

    def is_connected(self) -> bool:
        return True

    def describe(self) -> str:
        return "MOCK SENSORS (SIMULATED DATA)"

    def _values(self) -> dict:
        hours = (time.time() - self._t0) / 3600
        daily = math.sin(2 * math.pi * hours / 24)
        self._level = max(5.0, self._level - self.rng.uniform(0, 0.002))  # slow evaporation
        vals = {}
        for k in SENSOR_FIELDS:
            base = self._level if k == "water_level_cm" else BASELINE[k]
            if k in ("air_temp_c", "water_temp_c"):
                base += 0.5 * daily
            v = base + self.rng.gauss(0, NOISE[k])
            vals[k] = None if self.rng.random() < self.failure_rate else round(v, 2)
        return vals

    def make_line(self) -> str:
        obj = {"type": "reading", "timestamp": to_iso(now()), **self._values(), "simulated": True}
        line = json.dumps(obj)
        if self.rng.random() < self.malformed_rate:
            line = line[: self.rng.randint(1, len(line) - 2)]
        return line

    def read_line(self, timeout: float = 1.0) -> str | None:
        """Blocking-ish read: returns a line every `interval` seconds, else None after timeout."""
        wait = self._last + self.interval - time.time()
        if wait > timeout:
            time.sleep(timeout)
            return None
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        return self.make_line()

    def close(self) -> None:
        pass
