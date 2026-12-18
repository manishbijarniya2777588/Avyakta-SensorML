"""
Scientific Evaluation Metrics & Trip-Level Cluster Bootstrap Statistics.
Never evaluates correlated overlapping windows as independent i.i.d. points for CIs.
"""
import math
from typing import Dict, List, Tuple
import numpy as np


def compute_roc_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC-AUC, PR-AUC (Average Precision), plus curve points without external sklearn dependency."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0, np.array([0, 1]), np.array([0, 1]), np.array([0, 1]), np.array([1, 0])

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]

    tps = np.cumsum(y_sorted == 1).astype(np.float64)
    fps = np.cumsum(y_sorted == 0).astype(np.float64)

    tpr = np.concatenate(([0.0], tps / n_pos))
    fpr = np.concatenate(([0.0], fps / n_neg))
    roc_auc = float(np.trapezoid(tpr, fpr))

    prec = tps / (tps + fps)
    rec = tps / n_pos
    # Standard step Average Precision
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    pr_auc = float(np.sum((rec - rec_prev) * prec))

    return roc_auc, pr_auc, fpr, tpr, np.concatenate(([0.0], rec)), np.concatenate(([1.0], prec))


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    spec = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (rec + spec)
    roc_auc, pr_auc, *_ = compute_roc_pr_auc(y_true, y_score)

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def select_threshold_on_validation(y_val: np.ndarray, scores_val: np.ndarray, min_specificity: float = 0.85) -> Tuple[float, Dict[str, float]]:
    """Select optimal F1 threshold strictly on validation set subject to specificity >= min_specificity."""
    qs = np.unique(np.quantile(scores_val, np.linspace(0.50, 0.995, 100)))
    best_th = float(qs[0])
    best_metrics = evaluate_predictions(y_val, scores_val, best_th)
    best_score = -1.0

    for th in qs:
        m = evaluate_predictions(y_val, scores_val, float(th))
        if m["specificity"] >= min_specificity and m["f1"] > best_score:
            best_score = m["f1"]
            best_th = float(th)
            best_metrics = m

    if best_score < 0:
        # Fallback to max F1 if specificity floor not met
        for th in qs:
            m = evaluate_predictions(y_val, scores_val, float(th))
            if m["f1"] > best_score:
                best_score = m["f1"]
                best_th = float(th)
                best_metrics = m
    return best_th, best_metrics


def trip_cluster_bootstrap(
    trip_ids: List[str],
    y_by_trip: Dict[str, np.ndarray],
    score_by_trip: Dict[str, np.ndarray],
    threshold: float,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Cluster bootstrap resampling entire trips to compute unbiased 95% CIs (mean, lo95, hi95)."""
    rng = np.random.default_rng(seed)
    k = len(trip_ids)
    vals = {"f1": [], "precision": [], "recall": [], "roc_auc": [], "pr_auc": [], "specificity": []}

    for _ in range(n_boot):
        sampled = rng.choice(trip_ids, size=k, replace=True)
        yt = np.concatenate([y_by_trip[t] for t in sampled])
        ys = np.concatenate([score_by_trip[t] for t in sampled])
        if np.sum(yt == 1) == 0 or np.sum(yt == 0) == 0:
            continue
        m = evaluate_predictions(yt, ys, threshold)
        for key in vals:
            vals[key].append(m[key])

    out = {}
    for key, arr in vals.items():
        if arr:
            a = np.asarray(arr)
            out[key] = (float(np.mean(a)), float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975)))
        else:
            out[key] = (0.0, 0.0, 0.0)
    return out
