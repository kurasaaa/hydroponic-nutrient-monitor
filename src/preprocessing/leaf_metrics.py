"""Descriptive leaf colour / canopy measures from an RGB image (plain OpenCV, no ML).

Green pixels are segmented in HSV against the matte black background, then:
  canopy_fraction  share of the image covered by plant pixels (growth proxy)
  greenness_exg    mean Excess Green (2G - R - B, on 0-1 chromatic coordinates) of plant pixels
  mean_hue         mean OpenCV hue (0-179) of plant pixels; lower = more yellow

These document leaf appearance over time. They are NOT a nitrogen measurement.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULTS = {"hue_min": 25, "hue_max": 95, "saturation_min": 40, "value_min": 40}


def plant_mask(bgr: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    c = {**DEFAULTS, **(cfg or {})}
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([c["hue_min"], c["saturation_min"], c["value_min"]], np.uint8)
    hi = np.array([c["hue_max"], 255, 255], np.uint8)
    mask = cv2.inRange(hsv, lo, hi)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def leaf_metrics(bgr: np.ndarray | None, cfg: dict | None = None) -> dict:
    nan = {"canopy_fraction": None, "greenness_exg": None, "mean_hue": None}
    if bgr is None or bgr.size == 0:
        return nan
    mask = plant_mask(bgr, cfg) > 0
    if mask.sum() == 0:
        return {**nan, "canopy_fraction": 0.0}
    px = bgr[mask].astype(np.float64)
    b, g, r = px[:, 0], px[:, 1], px[:, 2]
    total = b + g + r + 1e-9
    exg = 2 * g / total - r / total - b / total
    hue = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 0][mask]
    return {"canopy_fraction": round(float(mask.mean()), 4),
            "greenness_exg": round(float(exg.mean()), 4),
            "mean_hue": round(float(hue.mean()), 2)}
