"""On-screen information panel for OpenCV windows, plus text formatting of sensor values."""
from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np

WHITE, GREY, GREEN, AMBER, RED, CYAN = ((240, 240, 240), (160, 160, 160), (80, 200, 80),
                                        (0, 180, 255), (60, 60, 230), (230, 200, 60))

SENSOR_DISPLAY = [
    ("water_temp_c", "Water temperature", "C", 1),
    ("air_temp_c", "Air temperature", "C", 1),
    ("humidity_pct", "Humidity", "%", 1),
    ("pressure_hpa", "Pressure", "hPa", 1),
    ("ph", "pH", "", 2),
    ("tds_ppm", "TDS", "ppm", 0),
    ("water_level_cm", "Water level", "cm", 1),
]


def fmt_value(v, unit: str, decimals: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "NaN (unavailable)"
    return f"{v:.{decimals}f} {unit}".strip()


def sensor_lines(reading, source_label: str) -> list[tuple[str, tuple]]:
    """[(text, colour)] for the latest sensor reading."""
    if reading is None:
        return [("Sensors: no data yet", AMBER)]
    lines = []
    if source_label == "simulated":
        lines.append(("SENSORS: SIMULATED (mock data)", AMBER))
    else:
        lines.append(("Sensors: ESP32 (real)", GREEN))
    lines.append((f"  @ {reading.timestamp.strftime('%H:%M:%S')}", GREY))
    for key, label, unit, dec in SENSOR_DISPLAY:
        lines.append((f"{label}: {fmt_value(reading.values.get(key), unit, dec)}", WHITE))
    pump = getattr(reading, "pump_state", "")
    if pump:
        colour = RED if pump.startswith("fault") else AMBER if pump == "filling" else WHITE
        lines.append((f"Top-up pump: {pump}", colour))
    return lines


def compose(frame: np.ndarray | None, lines: list[tuple[str, tuple]], panel_width: int = 430,
            view_height: int = 540) -> np.ndarray:
    """Scale the camera frame to view_height and attach a text panel on its right."""
    if frame is None:
        view = np.zeros((view_height, int(view_height * 16 / 9), 3), np.uint8)
        cv2.putText(view, "NO CAMERA IMAGE", (40, view_height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, RED, 2)
    else:
        h, w = frame.shape[:2]
        view = cv2.resize(frame, (int(w * view_height / h), view_height))
    panel = np.full((view_height, panel_width, 3), 30, np.uint8)
    y, step = 28, 24
    for text, colour in lines:
        scale, thick = (0.75, 2) if text.isupper() and len(text) < 28 else (0.55, 1)
        cv2.putText(panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
        y += step + (6 if scale > 0.6 else 0)
        if y > view_height - 10:
            break
    return np.hstack([view, panel])


def gui_available() -> bool:
    """False on a headless Linux box (e.g. Raspberry Pi over SSH), where cv2.imshow aborts the process."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def show(window: str, image: np.ndarray) -> int:
    """imshow + waitKey; returns the key code (or -1). Safe if no GUI is available."""
    try:
        cv2.imshow(window, image)
        return cv2.waitKey(1) & 0xFF
    except cv2.error:
        return -1


def window_closed(window: str) -> bool:
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True
