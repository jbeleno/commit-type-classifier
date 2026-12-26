"""Figures for unbalanced classes, with intervals that respect the projects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from commit_type.labels import LABELS

RESAMPLES = 1000
_CLASSES = len(LABELS)


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float


def confusion(types: np.ndarray, said: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Rows are what the author declared; columns, what the model says."""
    counts = np.bincount(types * _CLASSES + said, weights, minlength=_CLASSES**2)
    return counts.reshape(_CLASSES, _CLASSES)


def accuracy(table: np.ndarray) -> float:
    return float(np.trace(table) / table.sum())


def f1_by_type(table: np.ndarray) -> np.ndarray:
    return np.asarray(2 * np.diag(table) / np.maximum(table.sum(0) + table.sum(1), 1e-12))


def log_loss(types: np.ndarray, probability: np.ndarray) -> float:
    right = probability[np.arange(len(types)), types]
    return float(-np.log(np.clip(right, 1e-15, 1)).mean())


def top_two(types: np.ndarray, probability: np.ndarray) -> float:
    """How often the right type is one of the two that the tool shows."""
    best = np.argsort(-probability, axis=1)[:, :2]
    return float((best == types[:, None]).any(axis=1).mean())


def calibration_error(types: np.ndarray, probability: np.ndarray, groups: int = 10) -> float:
    """Average distance between how sure the model is and how often it is right."""
    sureness, right = probability.max(axis=1), probability.argmax(axis=1) == types
    parts = np.array_split(np.argsort(sureness, kind="stable"), groups)
    return float(
        sum(len(p) * abs(sureness[p].mean() - right[p].mean()) for p in parts) / len(types)
    )


def by_project(
    figures: Callable[[np.ndarray], np.ndarray], projects: np.ndarray, seed: int = 0
) -> list[Interval]:
    """Bootstrap whole projects: fifty commits by one team are not fifty independent facts."""
    _, member = np.unique(projects, return_inverse=True)
    count = int(member.max()) + 1
    random = np.random.default_rng(seed)
    draws = np.array(
        [
            figures(np.bincount(random.integers(0, count, count), minlength=count)[member] * 1.0)
            for _ in range(RESAMPLES)
        ]
    )
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    values = figures(np.ones(len(projects)))
    return [Interval(*map(float, row)) for row in zip(values, low, high, strict=True)]


def threshold_for(right: np.ndarray, sureness: np.ndarray, precision: float) -> float:
    """Lowest sureness from which the answers given are right ``precision`` of the time."""
    order = np.argsort(-sureness, kind="stable")
    reached = np.cumsum(right[order]) / np.arange(1, len(order) + 1) >= precision
    return float(sureness[order][np.flatnonzero(reached)[-1]]) if reached.any() else 1.0
