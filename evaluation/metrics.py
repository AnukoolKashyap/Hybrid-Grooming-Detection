"""
evaluation/metrics.py
=====================
Comprehensive evaluation for grooming detection.

Includes:
- F2 score (primary metric, recall-weighted)
- Threshold optimisation with recall constraint
- Conversation-level aggregation (MAX pooling)
- Early detection curve
- Cross-validation reporting
- Ablation study utilities
"""

from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve,
    roc_auc_score, fbeta_score, f1_score,
    precision_score, recall_score, average_precision_score
)


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true:    np.ndarray,
    y_proba:   np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Full metric suite at a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "threshold":          threshold,
        "f2":                 fbeta_score(y_true, y_pred, beta=2.0, zero_division=0),
        "f1":                 f1_score(y_true, y_pred, zero_division=0),
        "precision":          prec,
        "recall":             rec,
        "auc_roc":            roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0.0,
        "avg_precision":      average_precision_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0.0,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else 0.0,
        "true_positives":     int(tp),
        "true_negatives":     int(tn),
        "false_positives":    int(fp),
        "false_negatives":    int(fn),
        "total_positive":     int(y_true.sum()),
        "total_negative":     int((1 - y_true).sum()),
    }


def find_optimal_threshold(
    y_true:     np.ndarray,
    y_proba:    np.ndarray,
    min_recall: float = 0.95,
) -> Tuple[float, Dict]:
    """
    Find threshold that maximises F2 subject to recall >= min_recall.
    Matches paper's threshold optimisation strategy (Eq. 8).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    best_thresh = thresholds[0] if len(thresholds) > 0 else 0.5
    best_f2     = 0.0

    for i, thresh in enumerate(thresholds):
        r = recalls[i]
        p = precisions[i]
        if r < min_recall:
            continue
        f2 = (5 * p * r) / (4 * p + r) if (p + r) > 0 else 0.0
        if f2 > best_f2:
            best_f2     = f2
            best_thresh = thresh

    return best_thresh, compute_metrics(y_true, y_proba, best_thresh)


def threshold_sensitivity(
    y_true:  np.ndarray,
    y_proba: np.ndarray,
    steps:   int = 50,
) -> List[Dict]:
    """
    Compute F2 and Recall across threshold range [0.05, 0.95].
    Used for threshold sensitivity plot in paper.
    """
    results = []
    for thresh in np.linspace(0.05, 0.95, steps):
        m = compute_metrics(y_true, y_proba, thresh)
        results.append({
            "threshold": round(float(thresh), 3),
            "f2":        m["f2"],
            "recall":    m["recall"],
            "precision": m["precision"],
        })
    return results


# ---------------------------------------------------------------------------
# Conversation-level aggregation
# ---------------------------------------------------------------------------

def aggregate_to_conversation(
    window_records: List[Dict],
    threshold:      float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    MAX aggregation: conversation score = max window probability.
    Matches paper Eq. 2.

    Each record must have: conv_id, label, probability (float).
    Returns (conv_labels, conv_proba) arrays.
    """
    conv_proba: Dict[str, float] = defaultdict(float)
    conv_label: Dict[str, int]   = {}

    for rec in window_records:
        cid = rec["conv_id"]
        p   = rec["probability"]
        if p > conv_proba[cid]:
            conv_proba[cid] = p
        conv_label[cid] = rec["label"]

    conv_ids     = list(conv_label.keys())
    y_true       = np.array([conv_label[c] for c in conv_ids])
    y_proba      = np.array([conv_proba[c] for c in conv_ids])
    return y_true, y_proba


# ---------------------------------------------------------------------------
# Early detection curve — KEY NEW CONTRIBUTION
# ---------------------------------------------------------------------------

def early_detection_curve(
    window_records: List[Dict],
    threshold:      float = 0.5,
    n_points:       int   = 20,
    min_windows:    int   = 3,
) -> Dict:
    """
    Compute detection rate as a function of conversation depth seen.

    For each grooming conversation, find the FIRST window where the model
    predicts grooming. Report what fraction of conversations are detected
    by the time X% of messages have been seen.

    min_windows filters out single-window conversations (those with fewer
    than 15 messages) where 'detection at 100%' is trivially true by
    construction — they produce exactly one window so the first detection
    is always the last window. Including them drags the median to 100%
    even when the model detects multi-window conversations very early.
    Both populations are reported separately for transparency.

    Returns dict with:
        - "fractions":                 list of depth fractions [0,1]
        - "detection_rates":           cumulative detection rate at each
                                       fraction (multi-window convs only)
        - "median_detection_fraction": median depth at first detection
                                       (multi-window convs only)
        - "early_detection_rate":      fraction detected by 50% of conv
        - "very_early_detection_rate": fraction detected by 25% of conv
        - "n_grooming_convs_total":    all grooming convs in split
        - "n_multi_window_convs":      grooming convs with >= min_windows
        - "n_single_window_convs":     excluded short convs
        - "missed_count":              multi-window convs not detected
    """
    conv_windows: Dict[str, List[Dict]] = defaultdict(list)
    conv_labels:  Dict[str, int]        = {}

    for rec in window_records:
        cid = rec["conv_id"]
        conv_windows[cid].append(rec)
        conv_labels[cid] = rec["label"]

    grooming_convs     = {c for c, l in conv_labels.items() if l == 1}
    all_grooming_count = len(grooming_convs)
    single_window_count = 0
    missed_count        = 0

    first_detection: List[float] = []

    for cid in grooming_convs:
        windows = sorted(conv_windows[cid], key=lambda r: r["window_index"])
        total   = len(windows)

        # Exclude single-window conversations from EDC analysis
        if total < min_windows:
            single_window_count += 1
            continue

        detected_at = None
        for rec in windows:
            if rec.get("probability", 0.0) >= threshold:
                detected_at = (rec["window_index"] + 1) / total
                break

        if detected_at is None:
            missed_count += 1
            detected_at   = 1.0   # missed — assigned to end

        first_detection.append(detected_at)

    # Fallback if no multi-window grooming conversations exist
    if len(first_detection) == 0:
        fractions = np.linspace(0.0, 1.0, n_points + 1)
        return {
            "fractions":                   fractions.tolist(),
            "detection_rates":             [0.0] * len(fractions),
            "median_detection_fraction":   1.0,
            "early_detection_rate":        0.0,
            "very_early_detection_rate":   0.0,
            "n_grooming_convs_total":      all_grooming_count,
            "n_multi_window_convs":        0,
            "n_single_window_convs":       single_window_count,
            "missed_count":                missed_count,
            "note": "No multi-window grooming conversations found.",
        }

    first_detection = np.array(first_detection)
    fractions       = np.linspace(0.0, 1.0, n_points + 1)
    detection_rates = [float((first_detection <= f).mean()) for f in fractions]

    return {
        "fractions":                   fractions.tolist(),
        "detection_rates":             detection_rates,
        "median_detection_fraction":   float(np.median(first_detection)),
        "early_detection_rate":        float((first_detection <= 0.50).mean()),
        "very_early_detection_rate":   float((first_detection <= 0.25).mean()),
        "n_grooming_convs_total":      all_grooming_count,
        "n_multi_window_convs":        len(first_detection),
        "n_single_window_convs":       single_window_count,
        "missed_count":                missed_count,
        "first_detection_per_conv":    first_detection.tolist(),
    }


# ---------------------------------------------------------------------------
# Cross-validation reporting
# ---------------------------------------------------------------------------

def summarise_cv_results(fold_metrics: List[Dict]) -> Dict:
    """
    Compute mean ± std across CV folds for all metrics.
    """
    keys = [k for k in fold_metrics[0] if k != "fold" and isinstance(fold_metrics[0][k], (int, float))]
    summary = {}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics])
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return summary


def print_cv_summary(summary: Dict, title: str = "Cross-Validation Results"):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    for metric, stats in summary.items():
        print(f"  {metric:<25} {stats['mean']:.4f} ± {stats['std']:.4f}")
    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# Ablation study table builder
# ---------------------------------------------------------------------------

def print_ablation_table(ablation_results: List[Dict]):
    """
    Print a formatted ablation study table.
    Each entry: {"config": str, "f2": float, "recall": float, "precision": float}
    """
    print(f"\n{'='*70}")
    print(f"  Ablation Study Results")
    print(f"{'='*70}")
    print(f"  {'Configuration':<35} {'F2':>6} {'Recall':>8} {'Precision':>10}")
    print(f"  {'-'*60}")
    for row in ablation_results:
        print(f"  {row['config']:<35} {row['f2']:>6.4f} {row['recall']:>8.4f} {row['precision']:>10.4f}")
    print(f"{'='*70}\n")


def print_full_report(metrics: Dict, title: str = "Evaluation Results"):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    print(f"  Threshold:         {metrics['threshold']:.4f}")
    print(f"  F2 Score:          {metrics['f2']:.4f}  ← primary metric")
    print(f"  Recall:            {metrics['recall']:.4f}")
    print(f"  Precision:         {metrics['precision']:.4f}")
    print(f"  F1 Score:          {metrics['f1']:.4f}")
    print(f"  AUC-ROC:           {metrics['auc_roc']:.4f}")
    print(f"  Avg Precision:     {metrics['avg_precision']:.4f}")
    print(f"  FPR:               {metrics['false_positive_rate']:.4f}")
    print(f"  FNR:               {metrics['false_negative_rate']:.4f}")
    print(f"  TP: {metrics['true_positives']}  TN: {metrics['true_negatives']}  "
          f"FP: {metrics['false_positives']}  FN: {metrics['false_negatives']}")
    print(f"  Total Positive:    {metrics['total_positive']}")
    print(f"  Total Negative:    {metrics['total_negative']}")
    print(f"{'='*55}\n")
