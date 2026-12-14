"""Generate a SYNTHETIC image set for software testing only.

    python scripts/make_synthetic_dataset.py                 # -> data/synthetic/
    python scripts/make_synthetic_dataset.py --per-class 40 --out data/synthetic

Draws simple lettuce-like rosettes on a black background: darker green for CONTROL,
paler yellow-green for NITROGEN_WITHHELD. These images are NOT plants and must never be
used as research data. Filenames follow the Phase 2 convention (with plant IDs) so the
plant-grouped split can be exercised.
"""
import argparse
import sys
from datetime import datetime, timedelta

import _bootstrap  # noqa: F401
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.data.naming import build_image_id
from src.utils.config import resolve_path

COLOURS = {"CONTROL": (40, 120, 45), "NITROGEN_WITHHELD": (150, 170, 60)}


def draw_plant(rng: np.random.Generator, colour, size=256) -> Image.Image:
    img = Image.new("RGB", (size, size), (8, 8, 8))
    d = ImageDraw.Draw(img)
    cx, cy = size / 2 + rng.normal(0, 8), size / 2 + rng.normal(0, 8)
    n_leaves = rng.integers(6, 11)
    for k in range(n_leaves):
        ang = 2 * np.pi * k / n_leaves + rng.normal(0, 0.2)
        r = rng.uniform(45, 85)
        ex, ey = cx + r * np.cos(ang), cy + r * np.sin(ang)
        w = rng.uniform(22, 38)
        c = tuple(int(np.clip(v + rng.normal(0, 12), 0, 255)) for v in colour)
        d.ellipse([ex - w, ey - w * 0.7, ex + w, ey + w * 0.7], fill=c)
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=tuple(min(255, v + 30) for v in colour))
    return img.filter(ImageFilter.GaussianBlur(1.2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--plants", type=int, default=6, help="Plants per class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = resolve_path(args.out)
    t0 = datetime(2000, 1, 1, 12, 0, 0)  # obviously not a real collection date
    for cls, colour in COLOURS.items():
        (out / cls).mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            plant = i % args.plants + 1
            image_id = build_image_id(cls, 1 + i // (args.plants * 2), plant, t0 + timedelta(minutes=i))
            draw_plant(rng, colour).save(out / cls / f"{image_id}.jpg", quality=92)
    (out / "README_SYNTHETIC.txt").write_text(
        "SYNTHETIC IMAGES FOR SOFTWARE TESTING ONLY - NOT PLANT DATA - NEVER USE AS RESEARCH DATA\n",
        encoding="utf-8")
    print(f"Wrote {2 * args.per_class} SYNTHETIC images to {out} (software testing only).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
