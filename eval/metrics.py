"""Evaluation and calibration metrics for binary AI-image detection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC via rank statistics (handles ties cleanly)."""
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)

    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(ranks[pos_mask].sum())
    u = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return u / (n_pos * n_neg)


def compute_ece_and_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bins."""
    bins: list[dict[str, Any]] = []
    n = len(y_true)
    if n == 0:
        return float("nan"), bins

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": 0,
                    "mean_confidence": None,
                    "observed_ai_freq": None,
                    "abs_gap": None,
                }
            )
            continue
        mean_conf = float(y_prob[mask].mean())
        obs_freq = float(y_true[mask].mean())
        gap = abs(mean_conf - obs_freq)
        ece += (count / n) * gap
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": count,
                "mean_confidence": round(mean_conf, 4),
                "observed_ai_freq": round(obs_freq, 4),
                "abs_gap": round(gap, 4),
            }
        )
    return float(ece), bins


def compute_binary_metrics(
    y_true: list[int] | np.ndarray,
    y_prob: list[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full classification, error-rate, ROC-AUC, and calibration metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    pred = (yp >= threshold).astype(np.int64)

    tp = int(((pred == 1) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    total = len(yt)

    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    roc_auc = compute_roc_auc(yt, yp)
    brier = float(np.mean((yp - yt) ** 2)) if total else float("nan")
    eps = 1e-7
    yp_clip = np.clip(yp, eps, 1.0 - eps)
    nll = float(-np.mean(yt * np.log(yp_clip) + (1 - yt) * np.log(1.0 - yp_clip))) if total else float("nan")
    ece, bins = compute_ece_and_bins(yt, yp, n_bins=10)

    def _r(val: float) -> float | None:
        return None if math.isnan(val) else round(val, 4)

    return {
        "n": total,
        "positives": int((yt == 1).sum()),
        "negatives": int((yt == 0).sum()),
        "threshold": threshold,
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "roc_auc": _r(roc_auc),
        "brier_score": _r(brier),
        "log_loss": _r(nll),
        "ece": _r(ece),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "reliability_bins": bins,
    }

