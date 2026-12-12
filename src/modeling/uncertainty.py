from __future__ import annotations

import math
from typing import Any

import numpy as np


def vote_distribution(vote_counts: dict[int, int], classes: tuple[int, int] = (0, 1)) -> dict[int, float]:
    total = max(sum(vote_counts.values()), 1)
    return {c: vote_counts.get(c, 0) / total for c in classes}


def predictive_entropy(distribution: dict[int, float]) -> float:
    return -sum(p * math.log(max(p, 1e-12)) for p in distribution.values() if p > 0)


def vote_margin(distribution: dict[int, float]) -> float:
    values = sorted(distribution.values(), reverse=True)
    if len(values) < 2:
        return values[0] if values else 0.0
    return values[0] - values[1]


def confidence_variance(samples: list[dict[str, Any]]) -> float:
    values = [float(sample.get("confidence_score", 0.5)) for sample in samples]
    return float(np.var(values)) if values else 0.0


def add_uncertainty_fields(record: dict[str, Any]) -> dict[str, Any]:
    distribution = vote_distribution(record["vote_counts"])
    record["prob_0"] = distribution[0]
    record["prob_1"] = distribution[1]
    record["entropy"] = predictive_entropy(distribution)
    record["vote_margin"] = vote_margin(distribution)
    record["confidence_variance"] = confidence_variance(record.get("samples", []))
    return record

