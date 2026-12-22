"""Shared evaluation helpers used by every phase (classical, quantum, hybrid)."""
import time
import tracemalloc

import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)


def compute_metrics(y, score, thr):
    """Threshold-free (pr_auc, roc_auc) plus threshold-based metrics at `thr` (pred = score >= thr).
    Precision is defined as 0.0 when nothing is predicted positive."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype="float64")
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision": float(precision), "recall": float(recall), "fpr": float(fpr), "f1": float(f1),
        "accuracy": float((tp + tn) / len(y)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def calibrate_thresholds(y_val, s_val, fpr_target=0.01):
    """Risk thresholds derived from the VALIDATION set only, then frozen before the test set is used.
       t_flag : score that maximises F1 on validation  -> boundary between LOW and MEDIUM (and the
                decision threshold used for recall/FPR/F1 in the benchmark)
       t_high : lowest score whose validation FPR <= fpr_target (but never below t_flag)
                -> boundary between MEDIUM and HIGH.
    With ~900 validation negatives a 1% FPR target means ~9 false positives: coarse, so we say so."""
    y = np.asarray(y_val).astype(int)
    s = np.asarray(s_val, dtype="float64")

    prec, rec, thr = precision_recall_curve(y, s)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    t_flag = float(thr[int(np.argmax(f1))])

    fpr, _, rthr = roc_curve(y, s, drop_intermediate=False)
    ok = np.where((fpr <= fpr_target) & np.isfinite(rthr))[0]
    if len(ok):
        t_fpr = float(rthr[ok[-1]])
    else:  # even the top-scored validation transaction is a false-positive cluster
        t_fpr = float(np.nextafter(s.max(), np.inf))
    return {"t_flag": t_flag, "t_high": float(max(t_flag, t_fpr)), "fpr_target": fpr_target}


def assign_tier(score, t_flag, t_high):
    """LOW / MEDIUM / HIGH from a model's own frozen thresholds."""
    if score >= t_high:
        return "HIGH"
    if score >= t_flag:
        return "MEDIUM"
    return "LOW"


def measure_latency(model, X_raw, n=100, warmup=5):
    """Per-transaction latency (batch size 1) of model.score on UNSCALED rows. Returns (mean_ms, median_ms)."""
    rows = np.asarray(X_raw, dtype="float64")[: n + warmup]
    for r in rows[:warmup]:
        model.score(r.reshape(1, -1))
    times = []
    for r in rows[warmup:]:
        t0 = time.perf_counter()
        model.score(r.reshape(1, -1))
        times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000), float(np.median(times) * 1000)


def measure_peak_memory(fn):
    """Peak PYTHON-heap memory (MiB) while running fn(), via tracemalloc.
    Caveat: native allocations (e.g. XGBoost's C++ code) are not tracked, so compare this column
    cautiously across libraries."""
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / (1024 * 1024)
