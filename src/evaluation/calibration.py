from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: list[int], y_prob: list[float], n_bins: int = 10) -> float:
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob_arr >= bins[i]) & (y_prob_arr < bins[i + 1] if i < n_bins - 1 else y_prob_arr <= bins[i + 1])
        if not mask.any():
            continue
        acc = y_true_arr[mask].mean()
        conf = y_prob_arr[mask].mean()
        ece += mask.mean() * abs(acc - conf)
    return float(ece)


def brier_score(y_true: list[int], y_prob: list[float]) -> float:
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    return float(np.mean((y_prob_arr - y_true_arr) ** 2))


def negative_log_likelihood(y_true: list[int], y_prob: list[float]) -> float:
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.clip(np.asarray(y_prob), 1e-8, 1 - 1e-8)
    return float(-np.mean(y_true_arr * np.log(y_prob_arr) + (1 - y_true_arr) * np.log(1 - y_prob_arr)))

