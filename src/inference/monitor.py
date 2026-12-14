"""Monitoring engine shared by run_inference.py and run_system.py (CLAUDE.md §22, §24, §35).

Loop: read webcam -> show sensors -> (on trigger) capture -> classify -> display ->
save image + prediction (+ sensor data, which SensorManager logs continuously).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2

from src.data.acquisition import save_image
from src.inference.predictor import UNCERTAIN, Prediction, Predictor
from src.logging_utils.csv_logger import CsvLogger
from src.preprocessing.leaf_metrics import leaf_metrics
from src.sensors.alerts import environment_warnings
from src.sensors.packet import SENSOR_FIELDS
from src.sensors.serial_source import PUMP_COMMAND
from src.training.model import ModelLoadError
from src.utils import display as D
from src.utils.config import get_device, resolve_path
from src.utils.timeutil import FILE_FMT, now, to_iso

INFERENCE_COLUMNS = [
    "timestamp", "image_id", "predicted_class", "confidence", "control_probability",
    "nitrogen_withheld_probability", *SENSOR_FIELDS,
    "top_class", "image_path", "sensor_timestamp", "timestamp_difference_seconds",
    "sensor_source", "warnings", "model_path",
    # secondary YOLO NPK model (public-data demonstration) + descriptive OpenCV leaf measures
    "npk_class", "npk_confidence", "npk_probabilities", "canopy_fraction", "greenness_exg", "mean_hue",
]
SENSOR_STALE_WARNING = "SENSORS: NO DATA"
SENSOR_STALE_SECONDS = 120
WINDOW = "HYDROPONIC PLANT MONITOR"


def load_predictor(cfg: dict, model_path: str | None = None, phase: int | None = None):
    """Return (predictor | None, message). Never raises for a missing/corrupt model."""
    phase = phase or int(cfg.get("project", {}).get("phase", 1))
    path = resolve_path(model_path or cfg["model"][f"phase{phase}_model_path"])
    try:
        pred = Predictor(path, cfg["model"]["confidence_threshold"], get_device(cfg["training"].get("device", "auto")))
    except ModelLoadError as exc:
        return None, f"ERROR: {exc}"
    return pred, f"Model loaded: {path} ({pred.meta.get('architecture')}, {pred.meta.get('phase_label', '')})"


class Monitor:
    def __init__(self, cfg: dict, camera, sensors, predictor: Predictor | None, model_path: str = "",
                 show_window: bool = True, save_images: bool = True, log_path: Path | None = None,
                 npk_predictor=None, notifier=None):
        self.cfg, self.camera, self.sensors, self.predictor = cfg, camera, sensors, predictor
        self.npk, self.notifier = npk_predictor, notifier
        self.model_path = model_path
        self.show_window = show_window
        self.save_images = save_images
        self.log = CsvLogger(log_path or resolve_path(cfg["logging"]["inference_log"]), INFERENCE_COLUMNS)
        self.image_dir = self.log.path.parent / "images"
        # the web dashboard creates this file to ask for an immediate capture
        self.capture_request = self.log.path.parent / "capture_request"
        self.pump_request = self.log.path.parent / "pump_request"   # dashboard pump buttons
        self.last_npk = None
        self._handled_request = None
        self.last_prediction: Prediction | None = None
        self.last_message = ""
        self.records: list[dict] = []

    # ---------------------------------------------------------------- inference
    def classify_frame(self, frame) -> dict | None:
        if frame is None:
            self.last_message = "No camera frame - classification skipped."
            print("WARNING: " + self.last_message)
            return None
        ts = now()
        reading, diff = self.sensors.closest(ts) if self.sensors else (None, None)
        image_id = f"INF_{ts.strftime(FILE_FMT)}"
        image_path = ""
        if self.save_images:
            self.image_dir.mkdir(parents=True, exist_ok=True)
            p, n = self.image_dir / f"{image_id}.jpg", 1
            while p.exists():
                p, n = self.image_dir / f"{image_id}_{n:02d}.jpg", n + 1
            image_id = p.stem
            if save_image(frame, p):
                image_path = str(p)
        pred = self.predictor.predict(frame) if self.predictor else None
        self.last_prediction = pred
        values = reading.values if reading else {}
        warnings = environment_warnings(values, self.cfg, reading.pump_state if reading else "")
        npk = None
        if self.npk:
            try:
                npk = self.npk.predict(frame)
            except Exception as exc:  # never stop monitoring because the optional model failed
                print(f"WARNING: NPK model failed: {exc}")
        self.last_npk = npk
        leaf = leaf_metrics(frame, self.cfg.get("leaf_metrics"))
        row = {
            "timestamp": to_iso(ts), "image_id": image_id,
            "predicted_class": pred.predicted_class if pred else "NO_MODEL",
            "confidence": round(pred.confidence, 4) if pred else None,
            "control_probability": round(pred.probability_control, 4) if pred else None,
            "nitrogen_withheld_probability": round(pred.probability_nitrogen_withheld, 4) if pred else None,
            **{k: values.get(k) for k in SENSOR_FIELDS},
            "top_class": pred.top_class if pred else "",
            "image_path": image_path,
            "sensor_timestamp": to_iso(reading.timestamp) if reading else "NaN",
            "timestamp_difference_seconds": round(diff, 3) if diff is not None else None,
            "sensor_source": self.sensors.source_label if (self.sensors and reading) else "none",
            "warnings": "; ".join(warnings), "model_path": self.model_path,
            "npk_class": npk.predicted_class if npk else "",
            "npk_confidence": round(npk.confidence, 4) if npk else None,
            "npk_probabilities": ";".join(f"{k}={v}" for k, v in npk.probabilities.items()) if npk else "",
            **leaf,
        }
        self.log.log(row)
        self.records.append(row)
        self.last_message = f"Classified {image_id}"
        self._print(row, pred)
        if self.notifier:  # full warning list, so the cooldown of other active warnings is kept
            self.notifier.check(self.current_warnings(), image_path or None)
        return row

    @staticmethod
    def _print(row: dict, pred: Prediction | None) -> None:
        print("\n" + "=" * 40 + "\nHYDROPONIC PLANT MONITOR  " + row["timestamp"])
        if pred:
            print(pred.display_text())
            if pred.predicted_class == UNCERTAIN:
                print(f"(below confidence threshold; most probable: {pred.top_class})")
        else:
            print("No CNN model loaded - no classification.")
        src = row["sensor_source"]
        print(f"Sensors ({'SIMULATED' if src == 'simulated' else src}):")
        for key, label, unit, dec in D.SENSOR_DISPLAY:
            print(f"  {label}: {D.fmt_value(row.get(key), unit, dec)}")
        if row["npk_class"]:
            print(f"NPK model (public-data demo): {row['npk_class']} ({row['npk_confidence']:.2f})")
        if row["canopy_fraction"] is not None:
            print(f"Leaf: canopy {row['canopy_fraction']:.3f}, ExG {row['greenness_exg']}, hue {row['mean_hue']}")
        if row["warnings"]:
            print("WARNINGS: " + row["warnings"])
        print("=" * 40)

    # ---------------------------------------------------------------- display
    def panel_lines(self) -> list:
        lines = [("HYDROPONIC PLANT MONITOR", D.CYAN), (now().strftime("%Y-%m-%d %H:%M:%S"), D.WHITE)]
        pred = self.last_prediction
        if self.predictor is None:
            lines.append(("No model - run train_model.py", D.RED))
        elif pred is None:
            lines.append(("Prediction: (press SPACE)", D.GREY))
        else:
            colour = D.AMBER if pred.predicted_class == UNCERTAIN else D.GREEN
            lines += [("CNN classification result:", D.GREY),
                      (pred.predicted_class.replace("_", "-"), colour),
                      (f"Confidence: {pred.confidence * 100:.1f} %", D.WHITE),
                      (f"CONTROL {pred.probability_control:.2f} | N-WITHHELD {pred.probability_nitrogen_withheld:.2f}",
                       D.GREY)]
        if self.last_npk:
            lines.append((f"NPK (demo): {self.last_npk.predicted_class} {self.last_npk.confidence * 100:.0f}%", D.GREY))
        lines.append(("", D.GREY))
        reading = self.sensors.latest() if self.sensors else None
        lines += D.sensor_lines(reading, self.sensors.source_label if self.sensors else "none")
        for w in environment_warnings(reading.values if reading else None, self.cfg,
                                      reading.pump_state if reading else ""):
            lines.append((w[:48], D.RED))
        if self.camera.error and self.camera.cap is None:
            lines.append(("CAMERA ERROR", D.RED))
        lines += [(self.last_message[:48], D.GREY), ("SPACE classify   q quit", D.GREY)]
        return lines

    # ---------------------------------------------------------------- alerts
    def current_warnings(self) -> list[str]:
        reading = self.sensors.latest() if self.sensors else None
        out = environment_warnings(reading.values if reading else None, self.cfg,
                                   reading.pump_state if reading else "")
        if self.sensors and (reading is None or (now() - reading.timestamp).total_seconds() > SENSOR_STALE_SECONDS):
            out.append(f"{SENSOR_STALE_WARNING} for > {SENSOR_STALE_SECONDS} s - ESP32 disconnected?")
        return out

    def _capture_requested(self) -> bool:
        try:
            mtime = self.capture_request.stat().st_mtime
        except OSError:
            return False
        if mtime == self._handled_request:   # could not delete it last time: do not capture again
            return False
        self._handled_request = mtime
        try:
            self.capture_request.unlink()
        except OSError:
            print(f"WARNING: cannot delete {self.capture_request} (permissions?).")
        return True

    def _handle_pump_request(self) -> None:
        try:
            cmd = self.pump_request.read_text().strip()
            self.pump_request.unlink()
        except OSError:
            return
        if not PUMP_COMMAND.fullmatch(cmd):   # file is written by the dashboard; never forward anything else
            print(f"WARNING: ignored pump request {cmd!r}")
            return
        send = getattr(self.sensors.source, "write_line", None) if self.sensors else None
        ok = bool(send and send(cmd))
        print(f"Pump command {cmd!r} " + ("sent to ESP32." if ok else "NOT sent (no ESP32 connected)."))

    # ---------------------------------------------------------------- loop
    def run(self, interval_seconds: float | None = None, duration_seconds: float | None = None,
            max_classifications: int | None = None, classify_immediately: bool = True) -> list[dict]:
        """interval None = manual trigger only (SPACE). Returns the inference records."""
        start = time.time()
        next_auto = start if classify_immediately else start + (interval_seconds or 0)
        next_alert_check = start + 10
        try:
            while True:
                frame = self.camera.read()
                trigger = interval_seconds is not None and time.time() >= next_auto
                trigger = self._capture_requested() or trigger
                self._handle_pump_request()
                if self.notifier and time.time() >= next_alert_check:
                    self.notifier.check(self.current_warnings())
                    next_alert_check = time.time() + 10
                if not self.show_window and interval_seconds is None and classify_immediately:
                    trigger = True
                if self.show_window:
                    key = D.show(WINDOW, D.compose(frame, self.panel_lines()))
                    if key in (ord("q"), 27) or D.window_closed(WINDOW):
                        break
                    if key in (ord(" "), ord("c")):
                        trigger = True
                if trigger:
                    self.classify_frame(frame)
                    getattr(self.camera, "advance", lambda: None)()  # ImageFileSource: next file
                    if interval_seconds is not None:
                        next_auto = time.time() + interval_seconds
                    if max_classifications and len(self.records) >= max_classifications:
                        break
                if duration_seconds is not None and time.time() - start >= duration_seconds:
                    break
                if not self.show_window:
                    time.sleep(0.05)
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            if self.show_window:
                cv2.destroyAllWindows()
        return self.records
