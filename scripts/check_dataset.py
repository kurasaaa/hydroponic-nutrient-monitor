"""Data quality checker (CLAUDE.md §38). Run before final model training.

    python scripts/check_dataset.py             # Phase 2 (default for this script)
    python scripts/check_dataset.py --phase 1

Reports: total images, images per class, images per plant, missing metadata, duplicate
images, corrupt images, missing sensor values, invalid timestamps,
simulated-sensor rows, and sync gaps. Writes reports/tables/data_quality_phase<N>.csv/.txt.
Exit code 0 = no blocking problem, 2 = problems found.
"""
import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from src.data.dataset import CLASSES, DatasetError, find_duplicates, load_dataset, validate_images
from src.data.metadata import SENSOR_TO_METADATA, read_metadata
from src.data.naming import parse_image_id
from src.utils.config import PROJECT_ROOT, ConfigError, load_config, resolve_path
from src.utils.timeutil import parse_iso


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase", type=int, choices=[1, 2], default=2)
    ap.add_argument("--root", default=None, help="Override Phase 2 folder (contains raw/ and metadata/)")
    args = ap.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    if args.root:
        base = resolve_path(args.root)
        cfg["phase2"]["raw_dir"] = str(base / "raw")
        cfg["phase2"]["metadata_file"] = str(base / "metadata" / "image_metadata.csv")

    out: list[str] = []
    problems: list[str] = []

    def say(line=""):
        out.append(line)
        print(line)

    try:
        df = load_dataset(cfg, PROJECT_ROOT, args.phase)
    except DatasetError as exc:
        print(f"ERROR: {exc}")
        return 1

    say(f"DATA QUALITY REPORT - Phase {args.phase}")
    say("=" * 50)
    say(f"Total images: {len(df)}")
    per_class = df["class_name"].value_counts().reindex(CLASSES, fill_value=0)
    say("Images per class:\n" + per_class.to_string())
    if per_class.min() == 0:
        problems.append("a class has no images")

    say("\nImages per plant:")
    if df["plant_id"].notna().any():
        per_plant = df.groupby(["class_name", "plant_id"]).size()
        say(per_plant.to_string())
        n_plants = df.groupby("class_name")["plant_id"].nunique().reindex(CLASSES, fill_value=0)
        say("Plants per class:\n" + n_plants.to_string())
        if n_plants.min() < cfg["training"].get("min_groups_per_class_for_group_split", 3):
            problems.append("fewer than 3 plants in a class: plant-level (leakage-free) split impossible")
    else:
        say("  no plant_id information available")

    _, corrupt = validate_images(df)
    say(f"\nCorrupt images: {len(corrupt)}")
    for p, why in corrupt:
        say(f"  {p}: {why}")
    if corrupt:
        problems.append(f"{len(corrupt)} corrupt image(s)")

    dups = find_duplicates(df)
    say(f"Duplicate image groups (byte-identical): {len(dups)}")
    for group in dups:
        say("  " + " == ".join(Path(p).name for p in group))
    if dups:
        problems.append(f"{len(dups)} duplicate image group(s)")

    rows = []
    if args.phase == 2:
        meta = read_metadata(resolve_path(cfg["phase2"]["metadata_file"]))
        names = set(df["path"].map(lambda s: Path(s).name))
        meta_names = set(meta["file_name"].dropna())
        no_meta = sorted(names - meta_names)
        orphan = sorted(meta_names - names)
        say(f"\nImages with missing metadata: {len(no_meta)}")
        for n in no_meta[:20]:
            say(f"  {n}")
        say(f"Metadata rows without an image file: {len(orphan)}")
        if no_meta:
            problems.append(f"{len(no_meta)} image(s) without metadata")

        m = meta[meta["file_name"].isin(names)].copy()
        required = ["image_id", "timestamp", "treatment", "collection_week", "plant_id"]
        incomplete = m[m[required].isna().any(axis=1)]
        say(f"Metadata rows with missing required fields: {len(incomplete)}")

        sensor_cols = list(SENSOR_TO_METADATA.values())
        say("\nMissing sensor values (NaN) per variable:")
        say(m[sensor_cols].isna().sum().to_string())
        sim = int((m["sensor_source"] == "simulated").sum())
        say(f"Images with SIMULATED sensor values: {sim}")
        if sim:
            problems.append(f"{sim} image(s) carry SIMULATED sensor values - not valid as measurements")

        bad_ts = [r.image_id for r in m.itertuples() if parse_iso(r.timestamp) is None]
        # the filename timestamp must agree with the metadata timestamp
        mismatch = []
        for r in m.itertuples():
            parsed, ts = parse_image_id(str(r.image_id)), parse_iso(r.timestamp)
            if parsed and ts and abs((parsed["timestamp"] - ts).total_seconds()) > 2:
                mismatch.append(r.image_id)
        say(f"Invalid timestamps: {len(bad_ts)}   filename/metadata timestamp mismatches: {len(mismatch)}")
        if bad_ts or mismatch:
            problems.append("invalid or inconsistent timestamps")

        gaps = pd.to_numeric(m["timestamp_difference_seconds"], errors="coerce").abs()
        if gaps.notna().any():
            say(f"Image-sensor sync gap (s): median {gaps.median():.2f}, max {gaps.max():.2f}")
        rows = m
    else:
        say("\n(Phase 1 public dataset: no per-image metadata or sensor values; "
            "metadata checks apply to Phase 2 only.)")

    say("\n" + ("PROBLEMS FOUND:\n  - " + "\n  - ".join(problems) if problems else "No blocking problems found."))
    tables = resolve_path(args.root) if args.root else resolve_path(cfg["reports"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"data_quality_phase{args.phase}.txt").write_text("\n".join(out), encoding="utf-8")
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(tables / f"data_quality_phase{args.phase}.csv", index=False)
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
