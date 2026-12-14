"""Complete monitoring system (CLAUDE.md §35).

    python scripts/run_system.py                  # ESP32 auto-detect; falls back to mock sensors
    python scripts/run_system.py --mock-sensors   # SIMULATED sensor values (clearly labelled)

Flow: load CNN -> connect webcam -> connect ESP32 -> read sensors continuously (logged to
logs/sensors/sensor_log.csv) -> every monitoring.inference_interval_seconds (and on SPACE):
capture image -> CNN classification -> display prediction + confidence -> save image,
prediction and synchronised sensor values (logs/inference/) -> continue monitoring.

Options for unattended / test runs:
    --no-window        console only
    --duration 60      stop after N seconds
    --interval 10      classification period in seconds
    --images a.jpg b.jpg   use image files instead of the webcam (end-to-end simulation)

Also runs the optional 4-class YOLO NPK model (yolo_npk in config.yaml) and Telegram alerts
(alerts in config.yaml). View everything in a browser with: python scripts/dashboard.py
"""
import argparse
import sys
import time

import _bootstrap  # noqa: F401

from src.inference.monitor import Monitor, load_predictor
from src.inference.npk_predictor import load_npk_predictor
from src.notify.telegram import TelegramNotifier
from src.sensors.manager import create_sensor_manager
from src.utils.display import gui_available
from src.utils.camera import Camera, ImageFileSource
from src.utils.config import PROJECT_ROOT, ConfigError, load_config, resolve_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--mock-sensors", action="store_true", help="Use SIMULATED sensor data")
    ap.add_argument("--model", default=None)
    ap.add_argument("--phase", type=int, choices=[1, 2], default=None)
    ap.add_argument("--interval", type=float, default=None, help="Seconds between automatic classifications")
    ap.add_argument("--duration", type=float, default=None, help="Stop after N seconds")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--images", nargs="+", default=None, help="Image files instead of webcam")
    ap.add_argument("--inference-log", default=None)
    ap.add_argument("--sensor-log", default=None)
    args = ap.parse_args()
    if not args.no_window and not gui_available():
        print("NOTE: no display found (headless / SSH). Running with --no-window.")
        args.no_window = True

    print("=" * 50 + "\nHYDROPONIC PLANT MONITOR - starting\n" + "=" * 50)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    if args.sensor_log:
        cfg["sensors"]["log_file"] = args.sensor_log

    # 1. Load CNN (the system keeps monitoring sensors even without a model)
    print("[1/3] Loading CNN ...")
    predictor, msg = load_predictor(cfg, args.model, args.phase)
    print("      " + msg.replace("\n", "\n      "))
    if predictor is None:
        print("      Continuing WITHOUT classification (sensor + image logging only).")
    npk, msg = load_npk_predictor(cfg)
    print("      " + msg)
    notifier, msg = TelegramNotifier.from_config(cfg)
    print("      " + msg)

    # 2. Webcam
    print("[2/3] Connecting webcam ...")
    if args.images:
        camera = ImageFileSource([resolve_path(p) for p in args.images])
        print(f"      Using {len(args.images)} image file(s) instead of a webcam.")
    else:
        c = cfg["camera"]
        camera = Camera(c["device_index"], c["width"], c["height"], c.get("capture_retries", 3))
        if camera.open():
            print(f"      Webcam {c['device_index']} opened at {camera.actual_resolution}")
        else:
            print(f"      WARNING: {camera.error}\n      Continuing; will keep retrying the camera.")

    # 3. ESP32 / mock sensors
    print("[3/3] Connecting sensors ...")
    sensors = create_sensor_manager(cfg, PROJECT_ROOT, mock=args.mock_sensors,
                                    interactive=not args.no_window).start()
    print(f"      {sensors.source.describe()}  -> logging to {sensors.logger.path}")
    time.sleep(0.5)

    interval = args.interval if args.interval is not None else cfg["monitoring"]["inference_interval_seconds"]
    print(f"\nMonitoring. Automatic classification every {interval:g} s"
          + ("" if args.no_window else "; press SPACE to classify now, q to quit") + ".\n")
    monitor = Monitor(cfg, camera, sensors, predictor,
                      model_path=str(predictor.model_path) if predictor else "",
                      show_window=not args.no_window,
                      save_images=cfg["monitoring"].get("save_inference_images", True),
                      log_path=resolve_path(args.inference_log) if args.inference_log else None,
                      npk_predictor=npk, notifier=notifier)
    try:
        records = monitor.run(interval_seconds=interval, duration_seconds=args.duration)
    finally:
        sensors.stop()
        camera.release()
    print(f"\nStopped. {len(records)} classification(s) this session.")
    print(f"  Sensor log:    {sensors.logger.path}")
    print(f"  Inference log: {monitor.log.path}")
    print(f"  Status:        {sensors.status()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
