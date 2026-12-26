"""The models under comparison, from no model at all to the one first published."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from commit_type.features import tokens
from commit_type.training.rules import RuleClassifier

SERVED = "tokens"
_ALPHAS = {"logisticregression__alpha": [0.5, 1.0, 2.0]}


@dataclass(frozen=True)
class Candidate:
    key: str
    label: str
    inputs: Callable[[pd.DataFrame], Any]
    estimator: Any
    grid: dict[str, list[Any]] = field(default_factory=dict)


def as_tokens(corpus: pd.DataFrame) -> np.ndarray:
    return _tokenised(corpus["message"], corpus["diff"])


def message_only(corpus: pd.DataFrame) -> np.ndarray:
    return _tokenised(corpus["message"], [""] * len(corpus))


def diff_only(corpus: pd.DataFrame) -> np.ndarray:
    return _tokenised([""] * len(corpus), corpus["diff"])


def candidates() -> tuple[Candidate, ...]:
    return (
        Candidate("majority", "Always “fix”", as_tokens, DummyClassifier(strategy="prior")),
        Candidate("rule", "Files and first verb", as_tokens, RuleClassifier()),
        Candidate("message", "Tokens, message only", message_only, _linear(), _ALPHAS),
        Candidate("published", "First published model", _identity, _published()),
        Candidate(SERVED, "Tokens, message and diff", as_tokens, _linear(), _ALPHAS),
    )


def _linear() -> Any:
    return make_pipeline(
        TfidfVectorizer(analyzer=_identity, sublinear_tf=True, min_df=5),
        LogisticRegression(max_iter=1000),
    )


def _published() -> Any:
    """Character n-grams of the diff and balanced classes, with the original settings."""
    words = TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    characters = TfidfVectorizer(
        max_features=30_000, ngram_range=(3, 5), analyzer="char_wb", sublinear_tf=True, min_df=2
    )
    return make_pipeline(
        make_column_transformer(
            (words, "message"),
            (characters, "diff"),
            (StandardScaler(), ["files_changed", "lines_added", "lines_removed"]),
        ),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


def _tokenised(messages: Any, diffs: Any) -> np.ndarray:
    found = np.empty(len(messages), dtype=object)
    for i, (message, diff) in enumerate(zip(messages, diffs, strict=True)):
        found[i] = tokens(message, diff)
    return found


def _identity(value: Any) -> Any:
    return value
