"""Re-evaluate a trained model on the test split of a training run.

    python scripts/evaluate_model.py                       # latest run, phase from config
    python scripts/evaluate_model.py --run logs/training/run_20260929_201500
    python scripts/evaluate_model.py --model models/phase1/best_model.pt --run <run_dir>

Uses the exact split.csv saved by train_model.py, so the test set is the same held-out
set (no re-splitting, no leakage). Regenerates metrics, confusion matrix and report.
"""
import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from src.training.evaluate import compute_metrics, write_reports
from src.training.model import ModelLoadError, load_checkpoint
from src.training.trainer import predict_proba
from src.utils.config import PROJECT_ROOT, ConfigError, get_device, load_config, resolve_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", default=None, help="Training run directory (default: latest)")
    ap.add_argument("--model", default=None, help="Model file (default: the run's model)")
    args = ap.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.run:
        run_dir = resolve_path(args.run)
    else:
        # Latest completed run that trained the configured phase's model (ignores custom/test runs).
        phase_model = resolve_path(cfg["model"][f"phase{int(cfg.get('project', {}).get('phase', 1))}_model_path"])
        runs = []
        for p in sorted(resolve_path(cfg["logging"]["training_dir"]).glob("run_*")):
            rp = p / "reproducibility.json"
            if (p / "split.csv").exists() and rp.exists():
                if Path(json.loads(rp.read_text(encoding="utf-8")).get("model_path", "")) == phase_model:
                    runs.append(p)
        if not runs:
            print(f"ERROR: no completed training run for {phase_model}. Run train_model.py first.")
            return 1
        run_dir = runs[-1]
    split_file = run_dir / "split.csv"
    if not split_file.exists():
        print(f"ERROR: {split_file} not found.")
        return 1

    repro = {}
    if (run_dir / "reproducibility.json").exists():
        repro = json.loads((run_dir / "reproducibility.json").read_text(encoding="utf-8"))
    model_path = resolve_path(args.model) if args.model else Path(repro.get("model_path", ""))
    device = get_device(cfg["training"]["device"])
    try:
        model, meta = load_checkpoint(model_path, device)
    except ModelLoadError as exc:
        print(f"ERROR: {exc}")
        return 1

    df = pd.read_csv(split_file)
    test_df = df[df["split"] == "test"]
    missing = [p for p in test_df["path"] if not Path(p).exists()]
    if missing:
        print(f"WARNING: {len(missing)} test image(s) no longer exist and are skipped.")
        test_df = test_df[~test_df["path"].isin(missing)]
    probs = predict_proba(model, test_df, meta["image_size"], cfg["training"]["batch_size"], device)
    y_true = test_df["label"].astype(int).to_numpy()
    metrics = compute_metrics(y_true, probs)

    phase_label = meta.get("phase_label", "unknown phase")
    if "custom dataset" in phase_label:
        for k in ("figures_dir", "metrics_dir", "tables_dir"):
            cfg["reports"][k] = str(run_dir / "reports" / k.replace("_dir", ""))
    outputs = write_reports(metrics, y_true, probs, cfg, PROJECT_ROOT, phase_label,
                            history=pd.read_csv(run_dir / "history.csv") if (run_dir / "history.csv").exists() else None,
                            extra={"reproducibility": repro, "evaluated_model": str(model_path)})
    print(f"{phase_label}\nRun: {run_dir}\nTest images: {metrics['n_samples']} {metrics['n_per_class']}")
    for k in ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"):
        v = metrics[k]
        print(f"  {k:18s} {v:.3f}" if v is not None else f"  {k:18s} undefined")
    print(f"  confusion matrix  {metrics['confusion_matrix']}  (rows=true, cols=pred)")
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
