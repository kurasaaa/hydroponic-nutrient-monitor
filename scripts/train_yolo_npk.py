"""Train the 4-class NPK YOLO classifier (YOLO11n-cls) that runs on a Raspberry Pi.

    python scripts/train_yolo_npk.py            # split + train + test + export
    python scripts/train_yolo_npk.py --no-export

Data: public FNNPK lettuce images (FN = fully nutritional, -N, -P, -K), which were grown
with induced deficiencies in a hydroponic setup. Exact duplicate files are removed before
splitting. FN has only 12 images, so FN training images are copied `minority_oversample`
times (augmentation makes each copy differ).

Outputs:
    models/yolo_npk/best.pt              (any PC / Pi)
    models/yolo_npk/best_ncnn_model/     (fastest on the Raspberry Pi, if export works)
    models/yolo_npk/best.onnx
    reports/yolo_npk/                    metrics.json, classification_report.csv,
                                         confusion_matrix.png, test_predictions.csv, training curves

These are results on a small PUBLIC dataset (demonstration of the pipeline), not the study's
experimental result (CLAUDE.md §3, §40).
"""
import argparse
import hashlib
import json
import platform
import random
import shutil
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.training.evaluate import classification_report_frame, compute_metrics, plot_confusion
from src.utils.config import ConfigError, load_config, resolve_path

# FNNPK folder -> readable class name (folder order fixes the class index)
CLASS_MAP = {"FN": "FULLY_NUTRITIONAL", "-N": "NITROGEN_DEFICIENT",
             "-P": "PHOSPHORUS_DEFICIENT", "-K": "POTASSIUM_DEFICIENT"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def unique_images(folder: Path) -> list[Path]:
    seen, out = set(), []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h not in seen:
                seen.add(h)
                out.append(p)
    return out


def split(files: list[Path], val_f: float, test_f: float, rng: random.Random):
    files = files[:]
    rng.shuffle(files)
    n_test = max(1, round(len(files) * test_f))
    n_val = max(1, round(len(files) * val_f))
    return files[n_val + n_test:], files[:n_val], files[n_val:n_val + n_test]


def build_splits(cfg: dict) -> tuple[Path, dict]:
    y = cfg["yolo_npk"]
    src, work = resolve_path(y["source_dir"]), resolve_path(y["work_dir"])
    if not src.exists():
        raise SystemExit(f"ERROR: {src} not found. Run: python scripts/download_dataset.py")
    if work.exists():
        shutil.rmtree(work)
    rng = random.Random(y["seed"])
    counts = {}
    for folder, name in CLASS_MAP.items():
        files = unique_images(src / folder)
        tr, va, te = split(files, y["val_fraction"], y["test_fraction"], rng)
        copies = y.get("minority_oversample", 1) if name == "FULLY_NUTRITIONAL" else 1
        for part, items in (("train", tr), ("val", va), ("test", te)):
            d = work / part / name
            d.mkdir(parents=True)
            for p in items:
                for k in range(copies if part == "train" else 1):
                    shutil.copy2(p, d / (f"{p.stem}_dup{k}{p.suffix}" if k else p.name))
        counts[name] = {"unique": len(files), "train": len(tr), "val": len(va), "test": len(te),
                        "train_after_oversample": len(tr) * copies}
    return work, counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install -r requirements.txt")
        return 1
    y = cfg["yolo_npk"]
    epochs = args.epochs or y["epochs"]
    work, counts = build_splits(cfg)
    print("Split (unique images per class):")
    print(pd.DataFrame(counts).T.to_string())

    run_dir = resolve_path("logs/training/yolo_npk")
    base = resolve_path(y["base_weights"])
    model = YOLO(str(base) if base.exists() else base.name)  # bare name -> ultralytics downloads it
    model.train(data=str(work), epochs=epochs, imgsz=y["image_size"], batch=y["batch"], seed=y["seed"],
                deterministic=True, device="cpu" if not _cuda() else 0, workers=0, patience=20,
                project=str(run_dir.parent), name=run_dir.name, exist_ok=True, plots=True,
                # physically plausible augmentation only (CLAUDE.md §18): no colour/hue shifts
                hsv_h=0.0, hsv_s=0.1, hsv_v=0.1, degrees=10, translate=0.05, scale=0.1,
                fliplr=0.5, flipud=0.0, mosaic=0.0, erasing=0.0, auto_augment=None, verbose=False)

    best = run_dir / "weights" / "best.pt"
    out_dir = resolve_path(y["model_path"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / "best.pt"
    # remove old exports so a stale NCNN/ONNX model never shadows the new best.pt
    shutil.rmtree(out_dir / "best_ncnn_model", ignore_errors=True)
    (out_dir / "best.onnx").unlink(missing_ok=True)
    shutil.copy2(best, final)

    # ---- held-out test set (never used for training or model selection)
    model = YOLO(str(final))
    names = [model.names[i] for i in range(len(model.names))]
    rows, y_true, y_prob = [], [], []
    for cls_dir in sorted((work / "test").iterdir()):
        for p in sorted(cls_dir.iterdir()):
            probs = model.predict(str(p), imgsz=y["image_size"], verbose=False)[0].probs.data.tolist()
            y_true.append(names.index(cls_dir.name))
            y_prob.append(probs)
            rows.append({"image": p.name, "true": cls_dir.name, "predicted": names[int(np.argmax(probs))],
                         "confidence": round(max(probs), 4)})
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    y_pred = y_prob.argmax(1)

    rep = resolve_path("reports/yolo_npk")
    rep.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(y_true, y_prob, names)
    metrics.update({"test_samples": int(len(y_true)), "split_counts": counts, "epochs_requested": epochs,
                    "architecture": "yolo11n-cls", "image_size": y["image_size"], "seed": y["seed"],
                    "dataset": str(resolve_path(y["source_dir"])), "python": platform.python_version(),
                    "note": "Public FNNPK images only; small test set. Pipeline demonstration, "
                            "not the study's experimental result."})
    (rep / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    classification_report_frame(y_true, y_pred, names).to_csv(rep / "classification_report.csv", index=False)
    pd.DataFrame(rows).to_csv(rep / "test_predictions.csv", index=False)
    plot_confusion(metrics["confusion_matrix"], rep / "confusion_matrix.png", "YOLO11n-cls NPK - held-out test set (public FNNPK)", names)
    for f in ("results.png", "results.csv"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, rep / f"training_{f}")
    print(f"\nTest set ({len(y_true)} images): accuracy {metrics.get('accuracy'):.3f}, "
          f"balanced accuracy {metrics.get('balanced_accuracy'):.3f}, macro F1 {metrics.get('f1_macro'):.3f}")
    print(f"Model: {final}\nReports: {rep}")

    if not args.no_export:
        for fmt in ("onnx", "ncnn"):
            try:
                exported = YOLO(str(final)).export(format=fmt, imgsz=y["image_size"])
                print(f"Exported {fmt}: {exported}")
            except Exception as exc:  # export is optional; the .pt model already works on the Pi
                print(f"WARNING: {fmt} export failed ({exc}). best.pt still works.")
    return 0


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


if __name__ == "__main__":
    sys.exit(main())
