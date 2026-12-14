"""Training loop: class-weighted cross-entropy, best-by-validation-loss checkpointing,
early stopping. The test split is never touched here (CLAUDE.md §15)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import ImageDataset
from src.preprocessing.transforms import eval_transform, train_transform
from src.training.model import build_model, save_checkpoint


def make_loader(df, transform, batch_size, shuffle, num_workers, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ImageDataset(df, transform), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=g)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def predict_proba(model, df, image_size, batch_size, device, num_workers=0) -> np.ndarray:
    loader = make_loader(df, eval_transform(image_size), batch_size, False, num_workers, 0)
    model.eval()
    probs = [torch.softmax(model(x.to(device)), 1).cpu().numpy() for x, _ in loader]
    return np.concatenate(probs) if probs else np.zeros((0, 2))


def train(df_split: pd.DataFrame, cfg: dict, device, model_path: Path, meta: dict,
          log=print) -> tuple[nn.Module, pd.DataFrame]:
    tr, mc, aug = cfg["training"], cfg["model"], cfg.get("augmentation", {})
    size, bs, seed = mc["image_size"], tr["batch_size"], tr["seed"]
    train_df = df_split[df_split["split"] == "train"]
    val_df = df_split[df_split["split"] == "val"]

    train_loader = make_loader(train_df, train_transform(size, aug), bs, True, tr["num_workers"], seed)
    val_loader = make_loader(val_df, eval_transform(size), bs, False, tr["num_workers"], seed)

    model = build_model(mc["architecture"], 2, mc.get("pretrained", True)).to(device)

    # Class weights counter class imbalance (e.g. Phase 1's small CONTROL class).
    counts = np.bincount(train_df["label"].astype(int), minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"], weight_decay=tr.get("weight_decay", 0))

    patience = tr.get("early_stopping_patience")
    best_loss, best_epoch, history = float("inf"), 0, []
    log(f"Training on {device} | train={len(train_df)} val={len(val_df)} | class weights={weights.tolist()}")
    for epoch in range(1, tr["epochs"] + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va = run_epoch(model, val_loader, criterion, device)
        improved = vl < best_loss
        if improved:
            best_loss, best_epoch = vl, epoch
            save_checkpoint(model_path, model, {**meta, "best_epoch": epoch, "best_val_loss": vl})
        history.append({"epoch": epoch, "train_loss": tl, "train_accuracy": ta,
                        "val_loss": vl, "val_accuracy": va, "seconds": round(time.time() - t0, 1)})
        log(f"epoch {epoch:3d}/{tr['epochs']}  train_loss={tl:.4f} train_acc={ta:.3f}  "
            f"val_loss={vl:.4f} val_acc={va:.3f}{'  *saved*' if improved else ''}")
        if patience and epoch - best_epoch >= patience:
            log(f"Early stopping: no validation-loss improvement for {patience} epochs.")
            break
    log(f"Best epoch {best_epoch} (val_loss={best_loss:.4f}) -> {model_path}")
    return model, pd.DataFrame(history)
