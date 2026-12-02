"""Continual-learning metrics (paper Eqs. 9-10; CITADEL Eqs. 13-15)."""

import numpy as np


def safe_metric(fn, y, s):
    return float(fn(y, s)) if 0 < y.sum() < len(y) else float("nan")


def cl_metrics(R):
    """Lifelong score (mean of the lower triangle), backward transfer and forward transfer of a results matrix
    R, where R[i, j] is the score on task j after training through task i."""
    c = len(R)
    lower = [R[i, j] for i in range(c) for j in range(i + 1)]
    bwt = [R[i, j] - R[j, j] for i in range(1, c) for j in range(i)]
    fwt = [R[i, j] for i in range(c - 1) for j in range(i + 1, c)]
    return dict(LL_PR_AUC=float(np.nanmean(lower)), BWT=float(np.nanmean(bwt)) if bwt else float("nan"),
                FWT=float(np.nanmean(fwt)) if fwt else float("nan"))


def chance_adjusted(R, prevalence):
    """(AP - pi_j) / (1 - pi_j) per column j: 0 = random scorer, 1 = perfect."""
    p = np.asarray(prevalence, dtype=float)[None, :]
    return (np.asarray(R, dtype=float) - p) / np.maximum(1 - p, 1e-12)
