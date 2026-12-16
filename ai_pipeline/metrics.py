"""Evaluation Metrics for Supervisor Milestone Report: CER, WER, and Quadratic Weighted Kappa (QWK)."""
from typing import List
import numpy as np

def calculate_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (Target: < 0.10 for English)."""
    ref, hyp = list(reference.strip()), list(hypothesis.strip())
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(float(dp[len(ref)][len(hyp)]) / len(ref), 4)

def calculate_qwk(human_scores: List[int], ai_scores: List[int], max_rating: int) -> float:
    """Quadratic Weighted Kappa (Target: > 0.60)."""
    y_true = np.asarray(human_scores, dtype=int)
    y_pred = np.asarray(ai_scores, dtype=int)
    n_ratings = max_rating + 1
    hist_true = np.bincount(y_true, minlength=n_ratings)
    hist_pred = np.bincount(y_pred, minlength=n_ratings)
    conf_mat = np.zeros((n_ratings, n_ratings))
    for t, p in zip(y_true, y_pred):
        conf_mat[t][p] += 1
    weights = np.zeros((n_ratings, n_ratings))
    for i in range(n_ratings):
        for j in range(n_ratings):
            weights[i][j] = ((i - j) ** 2) / ((n_ratings - 1) ** 2)
    expected = np.outer(hist_true, hist_pred) / len(y_true)
    denom = np.sum(weights * expected)
    return round(1.0 - (np.sum(weights * conf_mat) / denom), 4) if denom != 0 else 0.0
