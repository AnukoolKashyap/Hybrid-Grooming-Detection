"""
scripts/run_experiment.py
=========================
Main experiment runner for the Hybrid Grooming Detection system.

Usage:
    conda activate main_nlpenv
    cd <project_root>

    # Full pipeline (train + test + all experiments):
    python scripts/run_experiment.py --csv messages_clean.csv --mode full

    # Train only:
    python scripts/run_experiment.py --csv messages_clean.csv --mode train

    # Evaluate saved checkpoint:
    python scripts/run_experiment.py --csv messages_clean.csv --mode eval --checkpoint best_model.pt

    # 5-fold cross-validation:
    python scripts/run_experiment.py --csv messages_clean.csv --mode cv

    # Ablation study:
    python scripts/run_experiment.py --csv messages_clean.csv --mode ablation

Steps in 'full' mode:
    1. Load + index conversations
    2. Conversation-level 70/10/20 split (NO leakage)
    3. Generate sliding windows (w=15, stride=5)
    4. Train HybridGroomingModel
    5. Threshold optimisation on val set
    6. Full test set evaluation
    7. Early detection curve
    8. Cross-validation (5-fold)
    9. Ablation study
    10. Save all results to outputs/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizerFast

# --- path setup ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.pipeline import (
    load_conversations, split_conversations,
    get_kfold_splits, generate_windows,
    GroomingDataset, MODEL_NAME, WINDOW_SIZE, STRIDE,
)
from models.model import HybridGroomingModel, FocalLoss
from training.trainer import GroomingTrainer, collect_predictions
from evaluation.metrics import (
    compute_metrics, find_optimal_threshold,
    aggregate_to_conversation, early_detection_curve,
    threshold_sensitivity, summarise_cv_results,
    print_cv_summary, print_ablation_table, print_full_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"\nGPU: {torch.cuda.get_device_name(0)}\n")
    else:
        print("\nNo GPU found — running on CPU\n")
    return device


def make_loaders(
    train_records, val_records, test_records,
    tokenizer, batch_size: int = 16
):
    train_ds = GroomingDataset(train_records, tokenizer)
    val_ds   = GroomingDataset(val_records,   tokenizer)
    test_ds  = GroomingDataset(test_records,  tokenizer)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0),
    )


def build_model(device: torch.device, tokenizer=None) -> HybridGroomingModel:
    model = HybridGroomingModel(
        model_name="distilbert-base-uncased",
        n_linguistic_feats=25,
        n_behavioral_feats=6,
        hidden_dim=256,
        dropout1=0.3,
        dropout2=0.2,
    )
    # CRITICAL: resize embedding table to match tokenizer vocab after add_special_tokens.
    # Without this, the new special token IDs (e.g. [TURN], [SPEAKER_N]) are out-of-bounds
    # in the embedding matrix, causing a CUDA "srcIndex < srcSelectDimSize" assertion crash.
    if tokenizer is not None:
        model.bert.resize_token_embeddings(len(tokenizer))
    return model.to(device)


# ---------------------------------------------------------------------------
# Experiment 1: Main train + test
# ---------------------------------------------------------------------------

def run_train_test(args, conv_index, tokenizer, device):
    print("\n" + "="*60)
    print("  EXPERIMENT 1: Train + Test (70/10/20 split)")
    print("="*60)

    train_ids, val_ids, test_ids = split_conversations(conv_index)

    print(f"Generating windows (w={WINDOW_SIZE}, stride={STRIDE}) ...")
    t0 = time.time()
    train_recs = generate_windows(conv_index, train_ids)
    val_recs   = generate_windows(conv_index, val_ids)
    test_recs  = generate_windows(conv_index, test_ids)
    print(f"  Train: {len(train_recs):,} windows | Val: {len(val_recs):,} | Test: {len(test_recs):,} | {time.time()-t0:.0f}s")

    train_dl, val_dl, test_dl = make_loaders(
        train_recs, val_recs, test_recs, tokenizer, batch_size=16
    )

    model   = build_model(device, tokenizer)
    trainer = GroomingTrainer(
        model=model,
        train_loader=train_dl,
        val_loader=val_dl,
        device=device,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.10,
        epochs=args.epochs,
        patience=3,
        checkpoint_path=str(OUTPUT_DIR / "best_model.pt"),
    )
    history = trainer.train()

    # Save history
    with open(OUTPUT_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # --- Test evaluation ---
    print("\n--- Test Set Evaluation ---")
    test_preds = collect_predictions(model, test_dl, device)

    # Window-level
    y_true_w  = np.array([r["label"] for r in test_preds])
    y_proba_w = np.array([r["probability"] for r in test_preds])
    opt_thresh, window_metrics = find_optimal_threshold(y_true_w, y_proba_w, min_recall=0.95)
    print(f"\nOptimal threshold (window-level): {opt_thresh:.4f}")
    print_full_report(window_metrics, "Window-Level Test Results")

    # Conversation-level (MAX aggregation)
    y_true_c, y_proba_c = aggregate_to_conversation(test_preds)
    opt_thresh_c, conv_metrics = find_optimal_threshold(y_true_c, y_proba_c, min_recall=0.95)
    print(f"Optimal threshold (conv-level): {opt_thresh_c:.4f}")
    print_full_report(conv_metrics, "Conversation-Level Test Results (MAX pooling)")

    # Threshold sensitivity
    sensitivity = threshold_sensitivity(y_true_c, y_proba_c)

    # Early detection curve
    edc = early_detection_curve(test_preds, threshold=opt_thresh)
    print(f"\nEarly Detection Results:")
    print(f"  Median detection at: {edc['median_detection_fraction']*100:.1f}% of conversation seen")
    print(f"  Detected in first 50%: {edc['early_detection_rate']*100:.1f}% of grooming conversations")

    # Save all results
    results = {
        "window_metrics":     window_metrics,
        "conv_metrics":       conv_metrics,
        "optimal_threshold":  float(opt_thresh_c),
        "early_detection":    edc,
        "threshold_sensitivity": sensitivity,
        "history":            history,
    }
    with open(OUTPUT_DIR / "main_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {OUTPUT_DIR}/main_results.json")
    return model, opt_thresh_c, results


# ---------------------------------------------------------------------------
# Experiment 2: 5-fold cross-validation
# ---------------------------------------------------------------------------

def run_cross_validation(args, conv_index, tokenizer, device):
    print("\n" + "="*60)
    print("  EXPERIMENT 2: 5-Fold Cross-Validation")
    print("="*60)

    folds      = get_kfold_splits(conv_index, n_splits=5)
    fold_metrics = []

    for fold_idx, (train_ids, val_ids) in enumerate(folds):
        print(f"\n--- Fold {fold_idx+1}/5 ---")
        print(f"  Train convs: {len(train_ids)} | Val convs: {len(val_ids)}")

        train_recs = generate_windows(conv_index, train_ids)
        val_recs   = generate_windows(conv_index, val_ids)

        train_dl = DataLoader(GroomingDataset(train_recs, tokenizer),
                              batch_size=16, shuffle=True, num_workers=0)
        val_dl   = DataLoader(GroomingDataset(val_recs, tokenizer),
                              batch_size=16, shuffle=False, num_workers=0)

        model   = build_model(device, tokenizer)
        trainer = GroomingTrainer(
            model=model,
            train_loader=train_dl,
            val_loader=val_dl,
            device=device,
            learning_rate=2e-5,
            epochs=args.epochs,
            patience=3,
            checkpoint_path=str(OUTPUT_DIR / f"cv_fold{fold_idx+1}.pt"),
        )
        trainer.train()

        # Evaluate
        val_preds  = collect_predictions(model, val_dl, device)
        y_true_c, y_proba_c = aggregate_to_conversation(val_preds)
        _, metrics = find_optimal_threshold(y_true_c, y_proba_c, min_recall=0.95)
        metrics["fold"] = fold_idx + 1
        fold_metrics.append(metrics)
        print(f"  Fold {fold_idx+1} | F2={metrics['f2']:.4f} | "
              f"Recall={metrics['recall']:.4f} | Precision={metrics['precision']:.4f}")

    summary = summarise_cv_results(fold_metrics)
    print_cv_summary(summary, "5-Fold Cross-Validation Summary")

    cv_results = {"fold_metrics": fold_metrics, "summary": summary}
    with open(OUTPUT_DIR / "cv_results.json", "w") as f:
        json.dump(cv_results, f, indent=2)

    print(f"CV results saved to {OUTPUT_DIR}/cv_results.json")
    return cv_results


# ---------------------------------------------------------------------------
# Experiment 3: Ablation study
# ---------------------------------------------------------------------------

def run_ablation(args, conv_index, tokenizer, device):
    """
    Test 4 configurations to isolate each component's contribution.
    """
    print("\n" + "="*60)
    print("  EXPERIMENT 3: Ablation Study")
    print("="*60)

    train_ids, val_ids, _ = split_conversations(conv_index)
    train_recs = generate_windows(conv_index, train_ids)
    val_recs   = generate_windows(conv_index, val_ids)

    ablation_results = []

    configs = [
        {
            "name":        "DistilBERT only",
            "ling_feats":  False,
            "beh_feats":   False,
        },
        {
            "name":        "DistilBERT + Behavioral",
            "ling_feats":  False,
            "beh_feats":   True,
        },
        {
            "name":        "DistilBERT + Linguistic",
            "ling_feats":  True,
            "beh_feats":   False,
        },
        {
            "name":        "DistilBERT + Linguistic + Behavioral (Full)",
            "ling_feats":  True,
            "beh_feats":   True,
        },
    ]

    for cfg in configs:
        print(f"\n  Config: {cfg['name']}")

        # Zero out features if not used
        def zero_features(records, ling: bool, beh: bool):
            import copy
            out = copy.deepcopy(records)
            for r in out:
                if not ling:
                    r["linguistic_features"] = np.zeros(25, dtype=np.float32)
                if not beh:
                    r["behavioral_features"] = np.zeros(6, dtype=np.float32)
            return out

        tr = zero_features(train_recs, cfg["ling_feats"], cfg["beh_feats"])
        vr = zero_features(val_recs,   cfg["ling_feats"], cfg["beh_feats"])

        train_dl = DataLoader(GroomingDataset(tr, tokenizer), batch_size=16, shuffle=True,  num_workers=0)
        val_dl   = DataLoader(GroomingDataset(vr, tokenizer), batch_size=16, shuffle=False, num_workers=0)

        model   = build_model(device, tokenizer)
        trainer = GroomingTrainer(
            model=model,
            train_loader=train_dl,
            val_loader=val_dl,
            device=device,
            learning_rate=2e-5,
            epochs=args.epochs,
            patience=3,
            checkpoint_path=str(OUTPUT_DIR / f"ablation_{cfg['name'].replace(' ', '_')}.pt"),
        )
        trainer.train()

        val_preds = collect_predictions(model, val_dl, device)
        y_true_c, y_proba_c = aggregate_to_conversation(val_preds)
        _, metrics = find_optimal_threshold(y_true_c, y_proba_c, min_recall=0.95)

        ablation_results.append({
            "config":    cfg["name"],
            "f2":        metrics["f2"],
            "recall":    metrics["recall"],
            "precision": metrics["precision"],
            "auc_roc":   metrics["auc_roc"],
        })

    print_ablation_table(ablation_results)

    with open(OUTPUT_DIR / "ablation_results.json", "w") as f:
        json.dump(ablation_results, f, indent=2)

    print(f"Ablation results saved to {OUTPUT_DIR}/ablation_results.json")
    return ablation_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Hybrid Grooming Detection Experiment Runner")
    parser.add_argument("--csv",        required=True, help="Path to messages_clean.csv")
    parser.add_argument("--mode",       choices=["full", "train", "eval", "cv", "ablation"],
                        default="full")
    parser.add_argument("--checkpoint", default=None,  help="Checkpoint path for eval mode")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


def main():
    args    = parse_args()
    device  = get_device()

    print("Loading conversations ...")
    t0 = time.time()
    conv_index = load_conversations(args.csv)
    print(f"  {len(conv_index):,} conversations loaded in {time.time()-t0:.0f}s")

    print("Loading tokenizer ...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    # Add special tokens to match paper
    # Add [TURN] and enough [SPEAKER_N] tags to cover multi-participant conversations.
    # SpeakerMapper generates [SPEAKER_1], [SPEAKER_2], ... dynamically — if any ID is
    # missing from the vocabulary, CUDA will crash with an out-of-bounds embedding lookup.
    # 10 speakers covers virtually all real conversations in the dataset.
    speaker_tokens = [f"[SPEAKER_{i}]" for i in range(1, 31)]
    tokenizer.add_special_tokens({
        "additional_special_tokens": speaker_tokens + ["[TURN]"]
    })

    if args.mode == "train":
        run_train_test(args, conv_index, tokenizer, device)

    elif args.mode == "cv":
        run_cross_validation(args, conv_index, tokenizer, device)

    elif args.mode == "ablation":
        run_ablation(args, conv_index, tokenizer, device)

    elif args.mode == "full":
        run_train_test(args, conv_index, tokenizer, device)
        run_cross_validation(args, conv_index, tokenizer, device)
        run_ablation(args, conv_index, tokenizer, device)
        print(f"\n{'='*60}")
        print("  ALL EXPERIMENTS COMPLETE")
        print(f"  Results saved to: {OUTPUT_DIR}")
        print(f"{'='*60}\n")

    elif args.mode == "eval":
        if not args.checkpoint:
            print("ERROR: --checkpoint required for eval mode")
            sys.exit(1)
        train_ids, val_ids, test_ids = split_conversations(conv_index)
        test_recs  = generate_windows(conv_index, test_ids)
        test_dl    = DataLoader(GroomingDataset(test_recs, tokenizer),
                                batch_size=16, shuffle=False, num_workers=0)
        model = build_model(device, tokenizer)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        test_preds = collect_predictions(model, test_dl, device)
        y_true_c, y_proba_c = aggregate_to_conversation(test_preds)
        opt_thresh, conv_metrics = find_optimal_threshold(y_true_c, y_proba_c, min_recall=0.95)
        print_full_report(conv_metrics, "Test Results")
        edc = early_detection_curve(test_preds, threshold=opt_thresh)
        print(f"Median detection at: {edc['median_detection_fraction']*100:.1f}% of conversation")
        print(f"Detected in first 50%: {edc['early_detection_rate']*100:.1f}%")


if __name__ == "__main__":
    main()
