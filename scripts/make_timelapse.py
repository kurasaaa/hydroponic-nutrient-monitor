"""Make a time-lapse video from the photos the monitor saved.

    python scripts/make_timelapse.py                        # logs/inference/images -> reports/figures/timelapse.mp4
    python scripts/make_timelapse.py --every 60 --fps 12    # keep one photo per 60 min
    python scripts/make_timelapse.py --src data/phase2/raw/control

Each frame is stamped with its capture time (from the file name / file time).
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from src.utils.config import resolve_path

EXT = {".jpg", ".jpeg", ".png"}


def photo_time(p: Path) -> datetime:
    """INF_20261109_101500.jpg / CTRL_W02_P03_20260929_193501.jpg -> timestamp; else file mtime."""
    parts = p.stem.split("_")
    for i in range(len(parts) - 1):
        try:
            return datetime.strptime(parts[i] + parts[i + 1][:6], "%Y%m%d%H%M%S")
        except ValueError:
            continue
    return datetime.fromtimestamp(p.stat().st_mtime)


def select(files: list[Path], every_minutes: float) -> list[tuple[datetime, Path]]:
    items, out, last = sorted((photo_time(p), p) for p in files), [], None
    for t, p in items:
        if last is None or (t - last).total_seconds() >= every_minutes * 60:
            out.append((t, p))
            last = t
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="logs/inference/images")
    ap.add_argument("--out", default="reports/figures/timelapse.mp4")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--every", type=float, default=0, help="minimum minutes between frames (0 = all)")
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()
    src, out = resolve_path(args.src), resolve_path(args.out)
    frames = select([p for p in src.rglob("*") if p.suffix.lower() in EXT], args.every) if src.exists() else []
    if len(frames) < 2:
        print(f"Need at least 2 photos in {src} (found {len(frames)}). Run run_system.py for a while first.")
        return 1
    first = next((img for img in (cv2.imread(str(p)) for _, p in frames) if img is not None), None)
    if first is None:
        print(f"No readable photos in {src}.")
        return 1
    h = int(first.shape[0] * args.width / first.shape[1]) // 2 * 2
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, h))
    if not writer.isOpened():
        print(f"ERROR: cannot write {out} (mp4v codec unavailable?).")
        return 1
    n = 0
    for t, p in frames:
        img = cv2.imread(str(p))
        if img is None:
            print(f"skip unreadable {p.name}")
            continue
        img = cv2.resize(img, (args.width, h))
        cv2.putText(img, t.strftime("%Y-%m-%d %H:%M"), (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, t.strftime("%Y-%m-%d %H:%M"), (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(img)
        n += 1
    writer.release()
    print(f"Time-lapse: {out} ({n} frames, {n / args.fps:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
