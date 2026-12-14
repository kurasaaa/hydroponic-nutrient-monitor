"""Phase 2 image acquisition: live webcam preview + sensor values + metadata.

    python scripts/capture.py                              # interactive, ESP32 auto-detect
    python scripts/capture.py --mock-sensors               # simulated sensor values (clearly marked)
    python scripts/capture.py --treatment NITROGEN_WITHHELD --week 3 --plant 2

Keys in the preview window:
    SPACE / c   capture image          t   toggle treatment (CONTROL <-> NITROGEN_WITHHELD)
    p / P       plant number +1 / -1   w / W   collection week +1 / -1
    q / ESC     quit

Non-interactive (scripted) capture:
    python scripts/capture.py --treatment CONTROL --week 1 --plant 4 --auto 3 --no-preview
"""
import argparse
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from src.data.acquisition import capture_dataset_image
from src.data.metadata import metadata_logger
from src.sensors.alerts import environment_warnings
from src.sensors.manager import create_sensor_manager
from src.utils import display as D
from src.utils.camera import Camera
from src.utils.config import PROJECT_ROOT, ConfigError, load_config, resolve_path
from src.utils.timeutil import now

WINDOW = "Hydroponic capture"
TREATMENTS = ["CONTROL", "NITROGEN_WITHHELD"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--mock-sensors", action="store_true", help="Use SIMULATED sensor values")
    ap.add_argument("--treatment", choices=TREATMENTS, default="CONTROL")
    ap.add_argument("--week", type=int, default=1)
    ap.add_argument("--plant", type=int, default=1)
    ap.add_argument("--notes", default="")
    ap.add_argument("--auto", type=int, default=0, help="Capture N images automatically, then exit")
    ap.add_argument("--auto-interval", type=float, default=2.0)
    ap.add_argument("--no-preview", action="store_true", help="No window (scripted use)")
    ap.add_argument("--output-root", default=None,
                    help="Override data/phase2 (raw/ and metadata/ are created inside); used by tests")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.no_preview and not D.gui_available():
        if not args.auto:
            print("ERROR: no display found (headless / SSH). Use scripted capture, e.g.
"
                  "  python scripts/capture.py --treatment CONTROL --week 1 --plant 4 --auto 3 --no-preview
"
                  "or run on the Pi desktop / VNC for the live preview.")
            return 1
        args.no_preview = True
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.output_root:
        base = resolve_path(args.output_root)
        raw_root, meta_path = base / "raw", base / "metadata" / "image_metadata.csv"
        cfg["sensors"]["log_file"] = str(base / "sensor_log.csv")
    else:
        raw_root, meta_path = resolve_path(cfg["phase2"]["raw_dir"]), resolve_path(cfg["phase2"]["metadata_file"])
    meta_log = metadata_logger(meta_path)

    cam_cfg = cfg["camera"]
    cam = Camera(cam_cfg["device_index"], cam_cfg["width"], cam_cfg["height"], cam_cfg.get("capture_retries", 3))
    if not cam.open():
        print(f"ERROR: {cam.error}")
        print("Nothing can be captured without a camera. Fix the camera and re-run.")
        return 1
    print(f"Camera {cam_cfg['device_index']} opened at {cam.actual_resolution}")

    sensors = create_sensor_manager(cfg, PROJECT_ROOT, mock=args.mock_sensors,
                                    interactive=not args.no_preview and not args.auto).start()
    if sensors.source_label == "simulated":
        print("NOTE: sensor values are SIMULATED. Captured metadata is marked sensor_source=simulated.")
    time.sleep(0.3)

    state = {"treatment": args.treatment, "week": args.week, "plant": args.plant}
    captured, last_msg, last_auto = 0, "", 0.0
    preview = not args.no_preview
    try:
        while True:
            frame = cam.read()
            do_capture = False
            if args.auto:
                if time.time() - last_auto >= args.auto_interval:
                    do_capture, last_auto = True, time.time()
            if preview:
                reading = sensors.latest()
                lines = [("HYDROPONIC CAPTURE", D.CYAN), (now().strftime("%Y-%m-%d %H:%M:%S"), D.WHITE),
                         (f"Treatment: {state['treatment']}", D.GREEN if state["treatment"] == "CONTROL" else D.AMBER),
                         (f"Week {state['week']:02d}   Plant {state['plant']:02d}", D.WHITE),
                         (f"Captured this session: {captured}", D.GREY), ("", D.GREY)]
                lines += D.sensor_lines(reading, sensors.source_label)
                for w in environment_warnings(reading.values if reading else None, cfg,
                                              reading.pump_state if reading else ""):
                    lines.append((w, D.RED))
                if frame is None:
                    lines.append((f"CAMERA ERROR: {cam.error}", D.RED))
                lines += [("", D.GREY), (last_msg[:48], D.GREEN), ("SPACE capture  t treat  p/P plant", D.GREY),
                          ("w/W week  q quit", D.GREY)]
                key = D.show(WINDOW, D.compose(frame, lines))
                if key in (ord("q"), 27) or D.window_closed(WINDOW):
                    break
                if key in (ord(" "), ord("c")):
                    do_capture = True
                elif key == ord("t"):
                    state["treatment"] = TREATMENTS[1 - TREATMENTS.index(state["treatment"])]
                elif key == ord("p"):
                    state["plant"] += 1
                elif key == ord("P"):
                    state["plant"] = max(1, state["plant"] - 1)
                elif key == ord("w"):
                    state["week"] += 1
                elif key == ord("W"):
                    state["week"] = max(0, state["week"] - 1)
            elif frame is None:
                print(f"ERROR: {cam.error}")
                time.sleep(1)

            if do_capture:
                res = capture_dataset_image(frame, treatment=state["treatment"], week=state["week"],
                                            plant=state["plant"], sensors=sensors, cfg=cfg,
                                            raw_root=raw_root, metadata_log=meta_log, notes=args.notes)
                last_msg = res.message
                print(("OK: " if res.ok else "ERROR: ") + res.message)
                if res.ok:
                    captured += 1
                if args.auto and captured >= args.auto:
                    break
            if not preview and not args.auto:
                break
            if not preview:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        sensors.stop()
        cam.release()
        cv2.destroyAllWindows()
    print(f"Session finished: {captured} image(s) captured. Metadata: {meta_log.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
