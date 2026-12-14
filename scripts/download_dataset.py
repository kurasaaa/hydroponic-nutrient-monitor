"""Download the Phase 1 public dataset (Kaggle: baronn/lettuce-npk-dataset).

    python scripts/download_dataset.py

If the download is not possible (no internet / no Kaggle credentials), the script explains
where to place the dataset manually and exits without error.
"""
import argparse
import sys

import _bootstrap  # noqa: F401
from src.data.phase1 import download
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
    dataset = cfg["phase1"]["kaggle_dataset"]
    raw_dir = resolve_path(cfg["phase1"]["raw_dir"])
    print(f"Phase 1 dataset: {dataset}\nTarget directory: {raw_dir}")
    ok, msg = download(dataset, raw_dir)
    print(("OK: " if ok else "WARNING: ") + msg)
    if not ok:
        print(
            "\nManual alternative:\n"
            f"  1. Download https://www.kaggle.com/datasets/{dataset}\n"
            f"  2. Extract it so the class folders are inside:\n       {raw_dir}\n"
            "  3. Run: python scripts/prepare_dataset.py\n"
            "Development can continue meanwhile using: python scripts/make_synthetic_dataset.py"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
