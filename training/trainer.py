"""
training/trainer.py
===================
Training loop for the Hybrid Grooming Detection Model.

Features:
- Conversation-level data splitting (NO leakage)
- Focal Loss (alpha=0.75, gamma=2.0 — matches paper)
- AdamW + linear warmup scheduler
- Early stopping on validation F2
- Model checkpointing (best F2)
- Comprehensive logging
"""

from __future__ import annotations
import logging
import time
from pathlib import Path
from typing import Dict, Optional, List

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience: int = 3, min_delta: float = 0.001):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score = None

    def __call__(self, score: float) -> bool:
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter    = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class GroomingTrainer:
    """
    Full training workflow for HybridGroomingModel.

    Tracks F2 on validation set. Saves best checkpoint.
    Early stops after `patience` epochs without F2 improvement.
    """

    def __init__(
        self,
        model,
        train_loader:     DataLoader,
        val_loader:       DataLoader,
        device:           torch.device,
        learning_rate:    float = 2e-5,
        weight_decay:     float = 0.01,
        warmup_ratio:     float = 0.10,
        epochs:           int   = 10,
        gradient_clip:    float = 1.0,
        patience:         int   = 3,
        checkpoint_path:  str   = "best_model.pt",
        log_dir:          str   = "logs",
    ):
        self.model            = model.to(device)
        self.train_loader     = train_loader
        self.val_loader       = val_loader
        self.device           = device
        self.epochs           = epochs
        self.gradient_clip    = gradient_clip
        self.checkpoint_path  = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        # Loss
        from models.model import FocalLoss
        self.criterion = FocalLoss(alpha=0.75, gamma=2.0)

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Scheduler
        total_steps   = len(train_loader) * epochs
        warmup_steps  = int(total_steps * warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        self.early_stopping = EarlyStopping(patience=patience)
        self.history = {
            "train_loss": [], "val_loss": [],
            "val_f2": [], "val_recall": [], "val_precision": [],
        }
        self.best_f2          = 0.0
        self.best_model_state = None

    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(
            self.train_loader,
            desc=f"  Train E{epoch:02d}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        )

        for step, batch in enumerate(pbar, 1):
            input_ids   = batch["input_ids"].to(self.device)
            attn_mask   = batch["attention_mask"].to(self.device)
            ling_feats  = batch["linguistic_features"].to(self.device)
            beh_feats   = batch["behavioral_features"].to(self.device)
            labels      = batch["label"].to(self.device)

            self.optimizer.zero_grad()
            _, logits = self.model(input_ids, attn_mask, ling_feats, beh_feats)
            loss      = self.criterion(logits, labels)
            loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            avg_loss    = total_loss / step
            lr          = self.scheduler.get_last_lr()[0]
            pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")

        pbar.close()
        return total_loss / len(self.train_loader)

    # ------------------------------------------------------------------
    def _validate(self, epoch: int) -> Dict:
        from evaluation.metrics import compute_metrics, find_optimal_threshold

        self.model.eval()
        total_loss = 0.0
        all_probs, all_labels = [], []

        pbar = tqdm(
            self.val_loader,
            desc=f"  Val   E{epoch:02d}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        )

        with torch.no_grad():
            for step, batch in enumerate(pbar, 1):
                input_ids  = batch["input_ids"].to(self.device)
                attn_mask  = batch["attention_mask"].to(self.device)
                ling_feats = batch["linguistic_features"].to(self.device)
                beh_feats  = batch["behavioral_features"].to(self.device)
                labels     = batch["label"].to(self.device)

                probs, logits = self.model(input_ids, attn_mask, ling_feats, beh_feats)
                loss = self.criterion(logits, labels)

                total_loss  += loss.item()
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                pbar.set_postfix(val_loss=f"{total_loss/step:.4f}")

        pbar.close()

        y_true  = np.array(all_labels)
        y_proba = np.array(all_probs)

        opt_thresh, metrics = find_optimal_threshold(y_true, y_proba, min_recall=0.90)
        metrics["loss"]     = total_loss / len(self.val_loader)

        return metrics

    # ------------------------------------------------------------------
    def train(self) -> Dict:
        """Run full training loop. Returns history dict."""
        logger.info("Starting training | device=%s | epochs=%d", self.device, self.epochs)

        epoch_bar = tqdm(
            range(1, self.epochs + 1),
            desc="Epochs",
            unit="epoch",
            dynamic_ncols=True,
        )

        for epoch in epoch_bar:
            t0         = time.time()
            train_loss = self._train_epoch(epoch)
            val_m      = self._validate(epoch)
            elapsed    = time.time() - t0

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_m["loss"])
            self.history["val_f2"].append(val_m["f2"])
            self.history["val_recall"].append(val_m["recall"])
            self.history["val_precision"].append(val_m["precision"])

            # Update outer bar with key metrics
            epoch_bar.set_postfix(
                train_loss=f"{train_loss:.4f}",
                val_loss=f"{val_m['loss']:.4f}",
                F2=f"{val_m['f2']:.4f}",
                Recall=f"{val_m['recall']:.4f}",
            )

            # Print full summary line below the bars
            tqdm.write(
                f"\nEpoch {epoch:>2}/{self.epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_m['loss']:.4f} | "
                f"F2={val_m['f2']:.4f} | "
                f"Recall={val_m['recall']:.4f} | "
                f"Precision={val_m['precision']:.4f} | "
                f"time={elapsed:.0f}s"
            )

            # Checkpoint best model
            if val_m["f2"] > self.best_f2:
                self.best_f2          = val_m["f2"]
                self.best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                torch.save(self.model.state_dict(), self.checkpoint_path)
                tqdm.write(f"  ✓ Best model saved | F2={self.best_f2:.4f}")

            # Early stopping
            if self.early_stopping(val_m["f2"]):
                tqdm.write(f"\n  Early stopping at epoch {epoch} (patience={self.early_stopping.patience})")
                break

        epoch_bar.close()

        # Restore best
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
            print(f"\nRestored best model | F2={self.best_f2:.4f}")

        return self.history


# ---------------------------------------------------------------------------
# Inference: collect window-level predictions
# ---------------------------------------------------------------------------

def collect_predictions(
    model,
    dataloader: DataLoader,
    device:     torch.device,
) -> List[Dict]:
    """
    Run model over a DataLoader and return per-window prediction records.
    Each record: {conv_id, window_index, first_message_index, label, probability}
    """
    model.eval()
    records = []

    pbar = tqdm(dataloader, desc="  Inference", unit="batch", dynamic_ncols=True)

    with torch.no_grad():
        for batch in pbar:
            input_ids  = batch["input_ids"].to(device)
            attn_mask  = batch["attention_mask"].to(device)
            ling_feats = batch["linguistic_features"].to(device)
            beh_feats  = batch["behavioral_features"].to(device)
            probs, _   = model(input_ids, attn_mask, ling_feats, beh_feats)

            for i in range(len(probs)):
                records.append({
                    "conv_id":             batch["conv_id"][i],
                    "window_index":        int(batch["window_index"][i]),
                    "first_message_index": int(batch["first_message_index"][i]),
                    "label":               int(batch["label"][i].item()),
                    "probability":         float(probs[i].item()),
                })

    pbar.close()
    return records
