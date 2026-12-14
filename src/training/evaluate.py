"""Evaluation metrics and research-facing figures/tables (CLAUDE.md §17, §36)."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support, roc_auc_score)

from src.data.dataset import CLASSES


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, classes: list = CLASSES) -> dict:
    CLASSES = classes  # noqa: N806 - same helper serves the 4-class NPK model
    y_pred = probs.argmax(1)
    labels = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    m = {
        "n_samples": int(len(y_true)),
        "n_per_class": {c: int((y_true == i).sum()) for i, c in enumerate(CLASSES)},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": float(f.mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_matrix_labels": CLASSES,
    }
    if len(classes) == 2 and len(np.unique(y_true)) == 2:
        m["roc_auc"] = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        m["roc_auc"] = None
        m.setdefault("notes", []).append("ROC-AUC undefined: test set contains only one class.")
    return m


def classification_report_frame(y_true, y_pred, classes: list = CLASSES) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.reset_index().rename(columns={"index": "class"})


def plot_confusion(cm, path: Path, title: str, classes: list = CLASSES) -> None:
    CLASSES = classes  # noqa: N806
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.8 + 0.8 * (len(classes) - 2), 4.2 + 0.6 * (len(classes) - 2)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), [c.replace("_", "\n") for c in CLASSES])
    ax.set_yticks(range(len(CLASSES)), [c.replace("_", "\n") for c in CLASSES])
    ax.set_xlabel("Predicted treatment class")
    ax.set_ylabel("True treatment class")
    thresh = cm.max() / 2 if cm.size and cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=13)
    ax.set_title(textwrap.fill(title, 45), fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: pd.DataFrame, fig_dir: Path, suffix: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    for metric, fname, ylabel in (("loss", "training_loss.png", "Cross-entropy loss"),
                                  ("accuracy", "training_accuracy.png", "Accuracy")):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(history["epoch"], history[f"train_{metric}"], label="Training", marker="o", ms=3)
        ax.plot(history["epoch"], history[f"val_{metric}"], label="Validation", marker="s", ms=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(textwrap.fill(f"{ylabel} per epoch {suffix}", 70), fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=150)
        plt.close(fig)


def write_reports(metrics: dict, y_true, probs, cfg: dict, root: Path, phase_label: str,
                  history: pd.DataFrame | None = None, extra: dict | None = None) -> dict[str, Path]:
    rep = cfg["reports"]
    fig_dir, met_dir = root / rep["figures_dir"], root / rep["metrics_dir"]
    met_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"({phase_label})"
    out = {
        "confusion_matrix": fig_dir / "confusion_matrix.png",
        "classification_report": met_dir / "classification_report.csv",
        "metrics": met_dir / "metrics.json",
    }
    plot_confusion(metrics["confusion_matrix"], out["confusion_matrix"], f"Test-set confusion matrix {suffix}")
    classification_report_frame(np.asarray(y_true), np.asarray(probs).argmax(1)).to_csv(
        out["classification_report"], index=False)
    payload = {"phase": phase_label, **(extra or {}), "test_metrics": metrics}
    with open(out["metrics"], "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    if history is not None and len(history):
        plot_history(history, fig_dir, suffix)
        out["training_loss"] = fig_dir / "training_loss.png"
        out["training_accuracy"] = fig_dir / "training_accuracy.png"
    return out
