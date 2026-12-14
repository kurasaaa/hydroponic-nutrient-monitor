"""Prepare the Phase 1 dataset: map source folders onto the 2 study classes.

    python scripts/prepare_dataset.py

Keeps Fully-Nutritional (-> CONTROL) and Nitrogen-Deficient (-> NITROGEN_WITHHELD) images,
excludes phosphorus/potassium classes, drops corrupt and duplicate files, and writes
data/phase1/metadata/phase1_manifest.csv plus reports/tables/dataset_summary.csv.

Phase 2 images need no preparation step: they are captured directly into the
right folders by scripts/capture.py.
"""
import argparse
import sys

import _bootstrap  # noqa: F401
from src.data.phase1 import prepare
from src.utils.config import ConfigError, load_config, resolve_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    p1 = cfg["phase1"]
    raw, processed, meta = (resolve_path(p1[k]) for k in ("raw_dir", "processed_dir", "metadata_dir"))
    try:
        manifest = prepare(raw, processed, meta)
    except FileNotFoundError:
        print(f"ERROR: no images found in {raw}.\nRun: python scripts/download_dataset.py "
              "(or place the Kaggle dataset there manually).")
        return 1

    print(f"Source images scanned: {len(manifest)}")
    print(manifest.groupby(["class_name", "status"]).size().to_string())
    used = manifest[manifest["status"] == "used"]
    summary = used.groupby("class_name").size().rename("images").reset_index()
    summary.insert(0, "phase", 1)
    tables = resolve_path(cfg["reports"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "dataset_summary.csv", index=False)
    print(f"\nUsable images per class:\n{summary.to_string(index=False)}")
    unknown = manifest[manifest["status"].str.startswith("skipped: folder")]
    if len(unknown):
        print(f"\nWARNING: {len(unknown)} image(s) in unrecognised folders were skipped. "
              f"Check {meta / 'phase1_manifest.csv'}.")
    print("\nREMINDER: Phase 1 validates the software pipeline only; it is NOT the research dataset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
