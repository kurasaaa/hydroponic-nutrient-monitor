"""Train the CONTROL vs NITROGEN_WITHHELD CNN in one command.

    python scripts/train_model.py                 # phase from config.yaml (default 1)
    python scripts/train_model.py --phase 2       # researcher's own dataset
    python scripts/train_model.py --data-dir DIR  # any folder with CONTROL/ and NITROGEN_WITHHELD/

Pipeline: check dataset -> validate images -> class distribution -> leakage-safe split
-> train (best-by-validation) -> evaluate on the held-out test split -> metrics, plots,
report, reproducibility record.
"""
import argparse
import json
import platform
import sys
import traceback

import _bootstrap  # noqa: F401
import pandas as pd
import torch

from src.data.dataset import (CLASSES, DatasetError, load_dataset, scan_class_folders, split_dataset,
                              validate_images)
from src.training.evaluate import compute_metrics, write_reports
from src.training.model import load_checkpoint
from src.training.trainer import predict_proba, train
from src.utils.config import (PROJECT_ROOT, ConfigError, get_device, load_config, override, resolve_path,
                              set_seed)
from src.utils.timeutil import FILE_FMT, now, to_iso

PHASE_LABELS = {
    1: "Phase 1 - public dataset, PIPELINE VALIDATION ONLY (not a research result)",
    2: "Phase 2 - locally collected research dataset",
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase", type=int, choices=[1, 2], default=None)
    ap.add_argument("--data-dir", default=None, help="Folder containing CONTROL/ and NITROGEN_WITHHELD/")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--architecture", default=None)
    ap.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet weights")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    cfg = override(cfg, **{"training.epochs": args.epochs, "training.batch_size": args.batch_size,
                           "training.learning_rate": args.learning_rate, "model.architecture": args.architecture,
                           "training.device": args.device})
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False

    stamp = now().strftime(FILE_FMT)
    run_dir = resolve_path(cfg["logging"]["training_dir"]) / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(run_dir / "training_log.txt", "w", encoding="utf-8")

    def log(msg=""):
        print(msg)
        log_fh.write(msg + "\n")
        log_fh.flush()

    try:
        return run(args, cfg, run_dir, stamp, log)
    except (DatasetError, ConfigError) as exc:
        log(f"ERROR: {exc}")
        return 1
    except KeyboardInterrupt:
        log("Interrupted by user. The best model saved so far is kept.")
        return 130
    except Exception:
        log("ERROR: training failed unexpectedly:\n" + traceback.format_exc())
        return 1
    finally:
        log_fh.close()


def run(args, cfg, run_dir, stamp, log) -> int:
    seed = cfg["training"]["seed"]
    set_seed(seed)
    device = get_device(cfg["training"]["device"])

    # 1. Load dataset
    if args.data_dir:
        data_dir = resolve_path(args.data_dir)
        df = scan_class_folders(data_dir, {c: c for c in CLASSES})
        if df.empty:
            raise DatasetError(f"No images under {data_dir}/CONTROL or {data_dir}/NITROGEN_WITHHELD")
        phase_label = f"custom dataset {data_dir.name} - SOFTWARE TEST ONLY"
        model_path = PROJECT_ROOT / "models" / "custom" / data_dir.name / "best_model.pt"
        # Keep canonical reports/ for real phases; custom runs report inside the run folder.
        for k in ("figures_dir", "metrics_dir", "tables_dir"):
            cfg["reports"][k] = str(run_dir / "reports" / k.replace("_dir", ""))
        dataset_location = str(data_dir)
    else:
        phase = args.phase or int(cfg.get("project", {}).get("phase", 1))
        df = load_dataset(cfg, PROJECT_ROOT, phase)
        phase_label = PHASE_LABELS[phase]
        model_path = resolve_path(cfg["model"][f"phase{phase}_model_path"])
        dataset_location = cfg[f"phase{phase}"]["processed_dir" if phase == 1 else "raw_dir"]
    log(f"=== Training run {stamp} ===\n{phase_label}\nDevice: {device}")
    log(f"Found {len(df)} images")

    # 2-3. Validate files, drop unreadable
    df, bad = validate_images(df)
    for p, why in bad:
        log(f"  removed unreadable image: {p} ({why})")
    log(f"Readable images: {len(df)} (removed {len(bad)})")

    # 4. Class distribution
    dist = df["class_name"].value_counts().reindex(CLASSES, fill_value=0)
    log("Class distribution:\n" + dist.to_string())
    ratio = dist.max() / max(dist.min(), 1)
    if ratio > 3:
        log(f"WARNING: class imbalance {ratio:.1f}:1 - class-weighted loss is used; "
            "rely on balanced accuracy / per-class metrics, not accuracy alone.")

    # 5. Split
    tr = cfg["training"]
    df, info = split_dataset(df, tr["val_fraction"], tr["test_fraction"], seed,
                             tr.get("min_groups_per_class_for_group_split", 3))
    log(f"Split method: {info.method}")
    log("Split counts:\n" + pd.DataFrame(info.counts).T.to_string())
    for w in info.warnings:
        log(f"WARNING: {w}")
    df.to_csv(run_dir / "split.csv", index=False)

    # 6-10. Preprocess + augment + train + save best + history
    meta = {"architecture": cfg["model"]["architecture"], "classes": CLASSES,
            "image_size": cfg["model"]["image_size"], "trained_at": to_iso(now()),
            "phase_label": phase_label, "run_dir": str(run_dir), "seed": seed}
    model, history = train(df, cfg, device, model_path, meta, log=log)
    history.to_csv(run_dir / "history.csv", index=False)

    # 11-13. Evaluate the best checkpoint on the untouched test split
    model, _ = load_checkpoint(model_path, device)
    test_df = df[df["split"] == "test"]
    probs = predict_proba(model, test_df, cfg["model"]["image_size"], tr["batch_size"], device)
    y_true = test_df["label"].astype(int).to_numpy()
    metrics = compute_metrics(y_true, probs)
    metrics["n_test_images"] = int(len(test_df))

    # Reproducibility (CLAUDE.md §30)
    repro = {
        "run": stamp, "phase": phase_label, "python_version": platform.python_version(),
        "platform": platform.platform(), "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "device": str(device), "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dataset_location": dataset_location, "model_architecture": cfg["model"]["architecture"],
        "pretrained_imagenet": cfg["model"].get("pretrained", True),
        "image_resolution": cfg["model"]["image_size"], "batch_size": tr["batch_size"],
        "learning_rate": tr["learning_rate"], "epochs_configured": tr["epochs"],
        "epochs_run": int(len(history)), "best_epoch": int(history["val_loss"].idxmin() + 1),
        "random_seed": seed, "split_method": info.method, "split_counts": info.counts,
        "split_warnings": info.warnings, "removed_unreadable": len(bad), "model_path": str(model_path),
        "augmentation": cfg.get("augmentation", {}),
    }
    with open(run_dir / "reproducibility.json", "w", encoding="utf-8") as fh:
        json.dump(repro, fh, indent=2)

    outputs = write_reports(metrics, y_true, probs, cfg, PROJECT_ROOT, phase_label, history,
                            extra={"reproducibility": repro})
    tables = resolve_path(cfg["reports"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    summary = (df.groupby(["class_name", "split"]).size().unstack(fill_value=0)
               .reindex(columns=["train", "val", "test"], fill_value=0))
    summary["total"] = summary.sum(axis=1)
    summary.to_csv(tables / "dataset_summary.csv")

    report = [
        f"# Training report — {stamp}", "", f"**{phase_label}**", "",
        "Results are CNN classification results for the predicted treatment class. "
        "They are not a biological diagnosis.", "",
        f"- Architecture: {cfg['model']['architecture']} (ImageNet transfer learning: {cfg['model'].get('pretrained', True)})",
        f"- Device: {device}", f"- Split method: {info.method}",
        f"- Epochs run: {len(history)} (best epoch {repro['best_epoch']})", "",
        "## Sample counts", "", summary.to_markdown() if _has_tabulate() else summary.to_string(), "",
        "## Test-set metrics", "",
        f"- Test images: {metrics['n_samples']} ({metrics['n_per_class']})",
        f"- Accuracy: {metrics['accuracy']:.3f}", f"- Balanced accuracy: {metrics['balanced_accuracy']:.3f}",
        f"- Macro precision / recall / F1: {metrics['precision_macro']:.3f} / "
        f"{metrics['recall_macro']:.3f} / {metrics['f1_macro']:.3f}",
        f"- ROC-AUC: {metrics['roc_auc']:.3f}" if metrics["roc_auc"] is not None else "- ROC-AUC: undefined",
        f"- Confusion matrix (rows=true, cols=pred, order {CLASSES}): {metrics['confusion_matrix']}", "",
        "## Warnings / limitations", "", *[f"- {w}" for w in info.warnings or ["none"]],
    ]
    if metrics["n_samples"] < 30:
        report.append(f"- Test set has only {metrics['n_samples']} images: metrics have wide uncertainty.")
    (run_dir / "training_report.md").write_text("\n".join(report), encoding="utf-8")

    log("\n=== Test-set evaluation (held-out, never used for model selection) ===")
    log(json.dumps({k: metrics[k] for k in ("n_samples", "n_per_class", "accuracy", "balanced_accuracy",
                                           "f1_macro", "roc_auc", "confusion_matrix")}, indent=2))
    log(f"\nModel:   {model_path}\nRun log: {run_dir}")
    for name, path in outputs.items():
        log(f"{name}: {path}")
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())
