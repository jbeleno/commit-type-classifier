"""What anybody would try before training anything: look at the files and the first verb."""

from __future__ import annotations

from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from commit_type.labels import LABELS

_VERBS = {
    "chore": {"bump", "release", "upgrade"},
    "feat": {"add", "adds", "added", "allow", "create", "implement", "introduce", "new", "support"},
    "refactor": {
        "clean", "cleanup", "extract", "move", "refactor", "refactored", "remove", "rename",
        "replace", "simplify", "use",
    },
}  # fmt: skip


def by_rule(tokens: list[str]) -> str:
    if "docs:all" in tokens:
        return "docs"
    if "tests:all" in tokens:
        return "test"
    for label, verbs in _VERBS.items():
        if tokens and tokens[0].removeprefix("first:") in verbs:
            return label
    return "fix"


class RuleClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """The rule, answering how often it was right in training as its probability."""

    def fit(self, found: np.ndarray, types: np.ndarray) -> Self:
        said = self._say(found)
        counts = np.ones((len(LABELS), len(LABELS)))
        np.add.at(counts, (said, types), 1)
        self.rates_ = counts / counts.sum(axis=1, keepdims=True)
        self.classes_ = np.arange(len(LABELS))
        return self

    def predict_proba(self, found: np.ndarray) -> np.ndarray:
        return np.asarray(self.rates_[self._say(found)])

    @staticmethod
    def _say(found: np.ndarray) -> np.ndarray:
        return np.array([LABELS.index(by_rule(tokens)) for tokens in found], dtype=np.int64)
