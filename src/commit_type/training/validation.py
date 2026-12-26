"""Nested cross-validation where every commit is judged by a model that never saw its project.

Commits of one project share vocabulary, file names and habits. Splitting them at random
lets the model recognise the project instead of the kind of change.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold

from commit_type.labels import LABELS
from commit_type.training.candidates import Candidate
from commit_type.training.corpus import answers

log = logging.getLogger(__name__)

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3


@dataclass(frozen=True)
class OutOfFold:
    candidate: Candidate
    probability: np.ndarray
    fold: np.ndarray


def tune(candidate: Candidate, inputs: Any, types: np.ndarray, projects: np.ndarray) -> Any:
    """Fit on everything given, choosing settings on projects left aside."""
    if not candidate.grid:
        return clone(candidate.estimator).fit(inputs, types)
    folds = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        candidate.estimator, candidate.grid, scoring="neg_log_loss", cv=folds, error_score="raise"
    )
    return search.fit(inputs, types, groups=projects).best_estimator_


def out_of_fold(
    candidate: Candidate,
    corpus: pd.DataFrame,
    *,
    new_projects: bool = True,
    judged_on: Callable[[pd.DataFrame], Any] | None = None,
) -> OutOfFold:
    """Predict every commit; ``new_projects=False`` shows how much seeing them helps.

    ``judged_on`` shows the finished model something else than what it was trained with.
    """
    inputs, types = candidate.inputs(corpus), answers(corpus)
    shown = inputs if judged_on is None else judged_on(corpus)
    projects = corpus["project"].to_numpy()
    if new_projects:
        splitter = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=SEED)
        folds = splitter.split(inputs, types, projects)
    else:
        folds = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=SEED).split(inputs, types)
    probability = np.zeros((len(corpus), len(LABELS)))
    fold = np.empty(len(corpus), dtype=np.int64)
    started = time.perf_counter()
    for number, (train, test) in enumerate(folds):
        model = tune(candidate, _rows(inputs, train), types[train], projects[train])
        probability[np.ix_(test, model.classes_)] = model.predict_proba(_rows(shown, test))
        fold[test] = number
    log.info("%s: %.0f s", candidate.label, time.perf_counter() - started)
    return OutOfFold(candidate, probability, fold)


def _rows(inputs: Any, rows: np.ndarray) -> Any:
    return inputs.iloc[rows] if isinstance(inputs, pd.DataFrame) else inputs[rows]
