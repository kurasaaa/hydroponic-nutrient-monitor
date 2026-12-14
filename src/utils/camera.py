"""Webcam access that never crashes the application (CLAUDE.md §7, §32)."""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np


def _backend():
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    # Raspberry Pi / Linux: V4L2 directly (CAP_ANY may pick GStreamer and fail to open USB webcams)
    return cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY


def list_cameras(max_index: int = 5) -> list[int]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _backend())
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
        cap.release()
    return found


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, retries: int = 3):
        self.index, self.width, self.height, self.retries = index, width, height, retries
        self.cap = None
        self.error: str | None = None

    def open(self) -> bool:
        for attempt in range(1, self.retries + 1):
            cap = cv2.VideoCapture(self.index, _backend())
            if cap.isOpened():
                if sys.platform.startswith("linux"):
                    # MJPG: raw YUYV at 1280x720 is too much for many webcams over the Pi's USB bus
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                ok, frame = cap.read()
                if ok and frame is not None:
                    self.cap = cap
                    self.error = None
                    return True
            cap.release()
            time.sleep(0.5 * attempt)
        others = [i for i in list_cameras() if i != self.index]
        self.error = (f"Webcam index {self.index} could not be opened."
                      + (f" Other cameras found at index {others}; set camera.device_index in config.yaml."
                         if others else " No camera detected - check the connection / privacy settings."))
        return False

    @property
    def actual_resolution(self) -> tuple[int, int] | None:
        if not self.cap:
            return None
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> np.ndarray | None:
        """Return a BGR frame, or None. Tries to reopen once if the camera dropped out."""
        if self.cap is None and not self.open():
            return None
        ok, frame = self.cap.read()
        if ok and frame is not None:
            return frame
        self.release()
        if self.open():
            ok, frame = self.cap.read()
            if ok:
                return frame
        self.error = self.error or "Webcam stopped delivering frames."
        return None

    def grab_fresh(self, flush: int = 3) -> np.ndarray | None:
        """Discard buffered frames so the returned frame reflects 'now'."""
        frame = None
        for _ in range(flush + 1):
            frame = self.read()
            if frame is None:
                return None
        return frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.release()


class ImageFileSource:
    """Camera stand-in that serves images from files (inference on saved photos, tests)."""

    def __init__(self, paths):
        self.paths = [str(p) for p in paths]
        self.i = 0
        self.error: str | None = None
        self.cap = True

    def open(self) -> bool:
        return bool(self.paths)

    def read(self):
        if not self.paths:
            self.error = "no image files given"
            return None
        frame = cv2.imread(self.paths[self.i % len(self.paths)])
        if frame is None:
            self.error = f"could not read {self.paths[self.i % len(self.paths)]}"
        return frame

    def advance(self) -> None:
        self.i += 1

    def release(self) -> None:
        pass
