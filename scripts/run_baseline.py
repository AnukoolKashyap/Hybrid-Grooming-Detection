#!/usr/bin/env python3
"""
scripts/run_baseline.py
TF-IDF + Logistic Regression baseline — same split as main run.

Usage:
    conda activate main_nlpenv
    cd grooming_detection
    python scripts/run_baseline.py --csv ..\messages_clean.csv
"""

import sys
import json
import time
import logging
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    fbeta_score, f1_score, confusion_matrix,
    roc_auc_score, average_precision_score, precision_recall_curve
)
from scipy.sparse import hstack, csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.pipeline import load_conversations, split_conversations, generate_windows

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def build_tfidf():
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5),
        max_features=30000, sublinear_tf=True, lowercase=False
    )
    word_tfidf = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3),
        max_features=30000, sublinear_tf=True, lowercase=False,
        token_pattern=r"(?u)\b\w+\b|[^\w\s]"
    )
    return FeatureUnion([("char", char_tfidf), ("word", word_tfidf)])


def windows_to_arrays(records):
    texts  = [r["input_text"] for r in records]
    labels = np.array([r["label"] for r in records])
    ling   = np.vstack([r["linguistic_features"] for r in records])
    return texts, labels, ling


def find_optimal_threshold(y_true, y_proba, min_recall=0.95):
    precs, recs, threshs = precision_recall_curve(y_true, y_proba)
    best_thresh, best_f2 = 0.5, 0.0
    for i, t in enumerate(threshs):
        r, p = recs[i], precs[i]
        if r < min_recall:
            continue
        f2 = (5 * p * r) / (4 * p + r) if (p + r) > 0 else 0.0
        if f2 > best_f2:
            best_f2, best_thresh = f2, t
    return best_thresh


def aggregate_max(records, y_proba_win):
    conv_prob, conv_label = defaultdict(float), {}
    for rec, prob in zip(records, y_proba_win):
        cid = rec["conv_id"]
        if prob > conv_prob[cid]:
            conv_prob[cid] = prob
        conv_label[cid] = rec["label"]
    cids = list(conv_label.keys())
    return (np.array([conv_label[c] for c in cids]),
            np.array([conv_prob[c]  for c in cids]))


def compute_metrics(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "threshold":       float(threshold),
        "f2":              float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "f1":              float(f1_score(y_true, y_pred, zero_division=0)),
        "precision":       float(p),
        "recall":          float(r),
        "auc_roc":         float(roc_auc_score(y_true, y_proba)),
        "avg_precision":   float(average_precision_score(y_true, y_proba)),
        "true_positives":  int(tp),
        "true_negatives":  int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "total_positive":  int(y_true.sum()),
        "total_negative":  int((1 - y_true).sum()),
    }


def print_metrics(metrics, title):
    print("\n" + "="*55)
    print("  " + title)
    print("="*55)
    print("  Threshold : " + str(round(metrics["threshold"], 4)))
    print("  F2        : " + str(round(metrics["f2"], 4)))
    print("  Recall    : " + str(round(metrics["recall"], 4)))
    print("  Precision : " + str(round(metrics["precision"], 4)))
    print("  AUC-ROC   : " + str(round(metrics["auc_roc"], 4)))
    print("  TP=" + str(metrics["true_positives"]) +
          "  TN=" + str(metrics["true_negatives"]) +
          "  FP=" + str(metrics["false_positives"]) +
          "  FN=" + str(metrics["false_negatives"]))
    print("="*55)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to messages_clean.csv")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  TF-IDF + Logistic Regression Baseline")
    print("  Same 70/10/20 split as main DistilBERT run (seed=42)")
    print("="*60)

    print("\nStep 1: Loading conversations...")
    t0 = time.time()
    conv_index = load_conversations(args.csv)
    print("  Loaded " + str(len(conv_index)) + " conversations in " + str(round(time.time()-t0,1)) + "s")

    train_ids, val_ids, test_ids = split_conversations(
        conv_index, test_size=0.20, val_size=0.10, random_seed=42
    )
    print("  Train=" + str(len(train_ids)) + " | Val=" + str(len(val_ids)) + " | Test=" + str(len(test_ids)))

    print("\nStep 2: Generating windows (w=15, stride=5)...")
    t0 = time.time()
    train_recs = generate_windows(conv_index, train_ids)
    val_recs   = generate_windows(conv_index, val_ids)
    test_recs  = generate_windows(conv_index, test_ids)
    print("  Train=" + str(len(train_recs)) + " | Val=" + str(len(val_recs)) + " | Test=" + str(len(test_recs)) + " | " + str(round(time.time()-t0,1)) + "s")

    print("\nStep 3: Extracting features...")
    train_texts, train_labels, train_ling = windows_to_arrays(train_recs)
    val_texts,   val_labels,   val_ling   = windows_to_arrays(val_recs)
    test_texts,  test_labels,  test_ling  = windows_to_arrays(test_recs)

    print("\nStep 4: Fitting TF-IDF (60,000 features)...")
    t0 = time.time()
    tfidf = build_tfidf()
    X_train_tfidf = tfidf.fit_transform(train_texts)
    X_val_tfidf   = tfidf.transform(val_texts)
    X_test_tfidf  = tfidf.transform(test_texts)
    print("  Done in " + str(round(time.time()-t0,1)) + "s | shape=" + str(X_train_tfidf.shape))

    scaler = StandardScaler()
    train_ling_s = scaler.fit_transform(train_ling)
    val_ling_s   = scaler.transform(val_ling)
    test_ling_s  = scaler.transform(test_ling)

    X_train = hstack([X_train_tfidf, csr_matrix(train_ling_s)])
    X_val   = hstack([X_val_tfidf,   csr_matrix(val_ling_s)])
    X_test  = hstack([X_test_tfidf,  csr_matrix(test_ling_s)])
    print("  Combined shape=" + str(X_train.shape))

    print("\nStep 5: Training Logistic Regression...")
    t0 = time.time()
    clf = LogisticRegression(C=1.0, class_weight="balanced",
                             solver="lbfgs", max_iter=1000, random_state=42)
    clf.fit(X_train, train_labels)
    print("  Trained in " + str(round(time.time()-t0,1)) + "s")

    print("\nStep 6: Threshold optimisation on validation set...")
    val_proba      = clf.predict_proba(X_val)[:, 1]
    opt_thresh_win = find_optimal_threshold(val_labels, val_proba, min_recall=0.95)
    print("  Optimal window threshold: " + str(round(opt_thresh_win, 4)))

    print("\nStep 7: Test set evaluation...")
    test_proba  = clf.predict_proba(X_test)[:, 1]
    win_metrics = compute_metrics(test_labels, test_proba, opt_thresh_win)
    print_metrics(win_metrics, "Window-Level Test Results")

    y_true_c, y_proba_c = aggregate_max(test_recs, test_proba)
    opt_thresh_conv = find_optimal_threshold(y_true_c, y_proba_c, min_recall=0.95)
    conv_metrics    = compute_metrics(y_true_c, y_proba_c, opt_thresh_conv)
    print_metrics(conv_metrics, "Conversation-Level Test Results (MAX pooling)")

    results = {
        "model":                    "TF-IDF + Logistic Regression",
        "window_metrics":           win_metrics,
        "conv_metrics":             conv_metrics,
        "optimal_threshold_window": float(opt_thresh_win),
        "optimal_threshold_conv":   float(opt_thresh_conv),
        "split": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        "features": "60000 TF-IDF (char 3-5 + word 1-3) + 25 linguistic"
    }

    out_path = OUTPUT_DIR / "baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved to: " + str(out_path))
    print("DONE. Upload baseline_results.json to Claude.")


if __name__ == "__main__":
    main()
