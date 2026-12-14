"""Image <-> sensor timestamp association (CLAUDE.md §13)."""
from __future__ import annotations

from datetime import datetime
from typing import Sequence

from src.sensors.packet import SensorReading


def closest_reading(readings: Sequence[SensorReading], ts: datetime,
                    max_gap_seconds: float | None = None) -> tuple[SensorReading | None, float | None]:
    """Return (reading, signed_difference_seconds) for the valid reading closest in time to ts.

    difference = image_timestamp - sensor_timestamp (positive: sensor reading is older).
    Readings with no valid value at all are ignored. If the nearest reading is further than
    max_gap_seconds away, (None, None) is returned so no stale value is attached to the image.
    """
    best, best_abs = None, None
    for r in readings:
        if r.valid_count() == 0:
            continue
        gap = abs((ts - r.timestamp).total_seconds())
        if best_abs is None or gap < best_abs:
            best, best_abs = r, gap
    if best is None:
        return None, None
    if max_gap_seconds is not None and best_abs > max_gap_seconds:
        return None, None
    return best, (ts - best.timestamp).total_seconds()
