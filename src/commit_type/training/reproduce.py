"""The whole experiment in one call: corpus, comparison, served model and report."""

from __future__ import annotations

import logging
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from commit_type.model import Model
from commit_type.training import corpus as source
from commit_type.training import report
from commit_type.training.candidates import SERVED, candidates
from commit_type.training.evaluation import evaluate
from commit_type.training.validation import SEED, tune

log = logging.getLogger(__name__)


def reproduce(output: Path | None = None, sample: int | None = None) -> None:
    """Write the model and the report in the repository, or everything under ``output``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    corpus = source.load()
    if sample is not None and sample < len(corpus):
        # Whole projects, so that the small run has the same shape as the real one.
        part = GroupShuffleSplit(1, train_size=sample / len(corpus), random_state=SEED)
        rows, _ = next(part.split(corpus, groups=corpus["project"]))
        corpus = corpus.iloc[rows].reset_index(drop=True)

    evaluation = evaluate(corpus)
    served = next(candidate for candidate in candidates() if candidate.key == SERVED)
    projects = corpus["project"].to_numpy()
    fitted = tune(served, served.inputs(corpus), source.answers(corpus), projects)

    model = export(fitted, evaluation.acting.threshold, {
        "corpus_sha256": source.SHA256,
        "commits": len(corpus),
        "scikit_learn": version("scikit-learn"),
    })  # fmt: skip
    docs = (output or source.ROOT) / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    package = output or Path(__file__).parents[1]
    report.write(evaluation, docs, package / "metrics.json")
    model.save(package / "model.npz")
    log.info("wrote %s", docs / "evaluation.md")


def export(pipeline: Any, threshold: float, origin: dict[str, Any]) -> Model:
    """Keep only the arrays of a fitted pipeline, in the order the served model expects."""
    vectorizer, classifier = pipeline[0], pipeline[-1]
    return Model(
        vocabulary=tuple(vectorizer.get_feature_names_out()),
        idf=np.asarray(vectorizer.idf_, dtype=np.float64),
        weights=np.asarray(classifier.coef_, dtype=np.float64),
        intercept=np.asarray(classifier.intercept_, dtype=np.float64),
        threshold=threshold,
        origin=origin,
    )
