"""Contextual environment warnings (CLAUDE.md §20-§21).

These are monitoring flags for the researcher. pH/TDS do not diagnose nitrogen
status, and nothing here actuates hardware.
"""
from __future__ import annotations

import math

WATER_LOW_WARNING = "WATER LEVEL LOW"
PUMP_RUNNING = "TOP-UP PUMP RUNNING"
PUMP_FAILED = "TOP-UP FAILED"


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def pump_warnings(pump_state: str) -> list[str]:
    """Warnings for the ESP32 top-up pump (the PC never switches the pump; the ESP32 does)."""
    if pump_state == "filling":
        return [f"{PUMP_RUNNING} - reservoir is being topped up"]
    if pump_state.startswith("fault"):
        why = pump_state.partition(":")[2] or "unknown"
        return [f"{PUMP_FAILED} ({why}) - pump locked OFF. Check source tank, pump and HC-SR04, "
                "then send PUMP RESET or restart the ESP32"]
    return []


def environment_warnings(values: dict | None, cfg: dict, pump_state: str = "") -> list[str]:
    warnings = pump_warnings(pump_state)
    if not values:
        return warnings
    low = cfg.get("water_level", {}).get("low_threshold_cm")
    level = values.get("water_level_cm")
    if low is not None and not _nan(level) and level < low:
        warnings.append(f"{WATER_LOW_WARNING} ({level:.1f} cm < {low} cm) - manual top-up may be needed")
    return warnings
