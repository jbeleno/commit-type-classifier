"""Run the comparison and gather every figure of the report."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from commit_type.files import RIGHT_ENOUGH
from commit_type.labels import LABELS
from commit_type.training import metrics
from commit_type.training.candidates import SERVED, Candidate, candidates, diff_only
from commit_type.training.corpus import answers
from commit_type.training.metrics import Interval
from commit_type.training.validation import OutOfFold, out_of_fold


@dataclass(frozen=True)
class ModelResult:
    key: str
    label: str
    accuracy: Interval
    macro_f1: Interval
    log_loss: float
    top_two: float


@dataclass(frozen=True)
class TypeResult:
    label: str
    commits: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class Group:
    kind: str
    name: str
    commits: int
    accuracy: float
    always_most_common: float


@dataclass(frozen=True)
class Acting:
    """What happens when the tool only acts from ``threshold``, measured on folds left aside."""

    threshold: float
    share: float
    precision: float


@dataclass(frozen=True)
class FirstFive:
    """The task as it was first published: five types, without upkeep commits."""

    commits: int
    published: float
    served: float


@dataclass(frozen=True)
class Evaluation:
    commits: int
    projects: int
    models: tuple[ModelResult, ...]
    gain_over_published: Interval
    first_five: FirstFive
    seen_projects_accuracy: float
    diff_only_accuracy: float
    calibration_error: float
    types: tuple[TypeResult, ...]
    confusion: tuple[tuple[int, ...], ...]
    groups: tuple[Group, ...]
    acting: Acting
    curve: tuple[tuple[float, float], ...]

    def model(self, key: str) -> ModelResult:
        return next(model for model in self.models if model.key == key)


def evaluate(corpus: pd.DataFrame) -> Evaluation:
    types, projects = answers(corpus), corpus["project"].to_numpy()
    contenders = candidates()
    predictions = [out_of_fold(candidate, corpus) for candidate in contenders]
    served = predictions[[c.key for c in contenders].index(SERVED)]
    chosen = served.candidate
    seen = out_of_fold(chosen, corpus, new_projects=False)
    blind = out_of_fold(
        Candidate("diff", "Tokens, diff only", diff_only, chosen.estimator, chosen.grid), corpus
    )
    results, gain = _compare(predictions, types, projects)
    said = served.probability.argmax(axis=1)
    table = metrics.confusion(types, said)
    return Evaluation(
        commits=len(corpus),
        projects=int(corpus["project"].nunique()),
        models=results,
        gain_over_published=gain,
        first_five=_first_five(corpus, contenders),
        seen_projects_accuracy=_accuracy(seen, types),
        diff_only_accuracy=_accuracy(blind, types),
        calibration_error=metrics.calibration_error(types, served.probability),
        types=_by_type(table),
        confusion=tuple(tuple(int(n) for n in row) for row in table),
        groups=tuple(_groups(corpus, types, said)),
        acting=_acting(served, types),
        curve=_curve(served, types),
    )


def _compare(
    predictions: list[OutOfFold], types: np.ndarray, projects: np.ndarray
) -> tuple[tuple[ModelResult, ...], Interval]:
    said = [found.probability.argmax(axis=1) for found in predictions]
    keys = [found.candidate.key for found in predictions]
    served, published = keys.index(SERVED), keys.index("published")

    def figures(weights: np.ndarray) -> np.ndarray:
        tables = [metrics.confusion(types, answer, weights) for answer in said]
        accuracies = [metrics.accuracy(table) for table in tables]
        macro = [float(metrics.f1_by_type(table).mean()) for table in tables]
        return np.array([*accuracies, *macro, accuracies[served] - accuracies[published]])

    *intervals, gain = metrics.by_project(figures, projects)
    results = tuple(
        ModelResult(
            key=found.candidate.key,
            label=found.candidate.label,
            accuracy=intervals[i],
            macro_f1=intervals[i + len(predictions)],
            log_loss=metrics.log_loss(types, found.probability),
            top_two=metrics.top_two(types, found.probability),
        )
        for i, found in enumerate(predictions)
    )
    return results, gain


def _first_five(corpus: pd.DataFrame, contenders: tuple[Candidate, ...]) -> FirstFive:
    part = corpus[corpus["label"] != "chore"]
    types = answers(part)
    accuracy = {
        candidate.key: _accuracy(out_of_fold(candidate, part), types)
        for candidate in contenders
        if candidate.key in {"published", SERVED}
    }
    return FirstFive(len(part), accuracy["published"], accuracy[SERVED])


def _by_type(table: np.ndarray) -> tuple[TypeResult, ...]:
    f1 = metrics.f1_by_type(table)
    return tuple(
        TypeResult(
            label=label,
            commits=int(table[i].sum()),
            precision=float(table[i, i] / max(table[:, i].sum(), 1)),
            recall=float(table[i, i] / max(table[i].sum(), 1)),
            f1=float(f1[i]),
        )
        for i, label in enumerate(LABELS)
    )


def _groups(corpus: pd.DataFrame, types: np.ndarray, said: np.ndarray) -> list[Group]:
    changed = corpus["lines_added"] + corpus["lines_removed"]
    size = pd.cut(changed, [-1, 2, 5, 10, np.inf], labels=["1–2", "3–5", "6–10", "11+"])
    language = corpus["languages"].str.split(",").str[0]
    words = corpus["message"].str.count(r"\S+")
    length = pd.cut(words, [0, 4, 8, np.inf], labels=["1–4", "5–8", "9+"])
    return [
        Group(
            kind=kind,
            name=str(name),
            commits=len(rows),
            accuracy=float((types[rows] == said[rows]).mean()),
            always_most_common=float(np.bincount(types[rows]).max() / len(rows)),
        )
        for kind, values in (
            ("Lines changed", size),
            ("Words in the message", length),
            ("Language", language),
        )
        for name, rows in values.groupby(values, observed=True).indices.items()
    ]


def _acting(found: OutOfFold, types: np.ndarray) -> Acting:
    sureness = found.probability.max(axis=1)
    right = found.probability.argmax(axis=1) == types
    acts = np.zeros(len(types), dtype=bool)
    for fold in np.unique(found.fold):
        others = found.fold != fold
        limit = metrics.threshold_for(right[others], sureness[others], RIGHT_ENOUGH)
        acts[~others] = sureness[~others] >= limit
    return Acting(
        threshold=metrics.threshold_for(right, sureness, RIGHT_ENOUGH),
        share=float(acts.mean()),
        precision=float(right[acts].mean()) if acts.any() else 0.0,
    )


def _curve(
    found: OutOfFold, types: np.ndarray, points: int = 40
) -> tuple[tuple[float, float], ...]:
    """Share of commits answered against how often those answers are right."""
    order = np.argsort(-found.probability.max(axis=1), kind="stable")
    right = (found.probability.argmax(axis=1) == types)[order]
    ends = np.linspace(len(types) // points, len(types), points, dtype=int)
    return tuple((end / len(types), float(right[:end].mean())) for end in ends)


def _accuracy(found: OutOfFold, types: np.ndarray) -> float:
    return float((found.probability.argmax(axis=1) == types).mean())
