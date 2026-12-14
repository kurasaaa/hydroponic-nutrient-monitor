"""Real-time CNN inference: webcam -> preprocess -> CNN -> display + record.

    python scripts/run_inference.py                     # live window, SPACE = classify
    python scripts/run_inference.py --mock-sensors      # with SIMULATED sensor values
    python scripts/run_inference.py --once --no-window  # one capture, printed to console
    python scripts/run_inference.py --image photo.jpg   # classify saved image file(s)

Every inference is appended to logs/inference/inference_log.csv.
Results are CNN classification results (predicted treatment class), not a diagnosis.
"""
import argparse
import sys

import _bootstrap  # noqa: F401

from src.inference.monitor import Monitor, load_predictor
from src.sensors.manager import create_sensor_manager
from src.utils.display import gui_available
from src.utils.camera import Camera, ImageFileSource
from src.utils.config import PROJECT_ROOT, ConfigError, load_config, resolve_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="Model file (default: config phase model)")
    ap.add_argument("--phase", type=int, choices=[1, 2], default=None)
    ap.add_argument("--mock-sensors", action="store_true")
    ap.add_argument("--no-sensors", action="store_true", help="Classify without any sensor source")
    ap.add_argument("--image", nargs="+", default=None, help="Classify these image files instead of the webcam")
    ap.add_argument("--once", action="store_true", help="Classify one frame and exit")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--log", default=None, help="Inference CSV (default from config)")
    args = ap.parse_args()
    if not args.no_window and not gui_available():
        print("NOTE: no display found (headless / SSH). Running with --no-window.")
        args.no_window = True
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1

    predictor, msg = load_predictor(cfg, args.model, args.phase)
    print(msg)
    if predictor is None:
        return 1

    if args.image:
        camera = ImageFileSource([resolve_path(p) for p in args.image])
    else:
        c = cfg["camera"]
        camera = Camera(c["device_index"], c["width"], c["height"], c.get("capture_retries", 3))
        if not camera.open():
            print(f"ERROR: {camera.error}")
            return 1

    sensors = None
    if not args.no_sensors:
        sensors = create_sensor_manager(cfg, PROJECT_ROOT, mock=args.mock_sensors,
                                        interactive=not args.no_window).start()
        import time
        time.sleep(0.5)  # allow a first reading to arrive

    monitor = Monitor(cfg, camera, sensors, predictor, model_path=str(predictor.model_path),
                      show_window=not args.no_window and not args.image,
                      log_path=resolve_path(args.log) if args.log else None)
    try:
        if args.image:
            for _ in args.image:
                monitor.classify_frame(camera.read())
                camera.advance()
        else:
            headless_loop = args.no_window and not args.once
            monitor.run(interval_seconds=cfg["monitoring"]["inference_interval_seconds"] if headless_loop else None,
                        max_classifications=1 if args.once else None,
                        classify_immediately=args.once or args.no_window)
    finally:
        if sensors:
            sensors.stop()
        camera.release()
    print(f"\n{len(monitor.records)} inference record(s) written to {monitor.log.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
