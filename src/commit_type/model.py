"""The classifier that is served: one weight per token and type, in a file without code."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from commit_type.diff import Diff
from commit_type.features import tokens
from commit_type.files import RIGHT_ENOUGH, SHARES, decided_by, language
from commit_type.labels import LABELS

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Suggestion:
    """The answer for one commit. ``sure`` says whether it is safe to act on it."""

    label: str
    probabilities: dict[str, float]
    sure: bool
    evidence: tuple[str, ...]

    @property
    def probability(self) -> float:
        return self.probabilities[self.label]

    @property
    def runner_up(self) -> str:
        return sorted(self.probabilities, key=self.probabilities.__getitem__)[-2]


@dataclass(frozen=True)
class Model:
    """TF-IDF and multinomial logistic regression, reduced to the arrays they need."""

    vocabulary: tuple[str, ...]
    idf: FloatArray
    weights: FloatArray
    intercept: FloatArray
    threshold: float
    origin: dict[str, Any] = field(default_factory=dict)
    _column: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.weights.shape != (len(LABELS), len(self.vocabulary)):
            raise ValueError(f"{self.weights.shape} weights for {len(self.vocabulary)} tokens")
        object.__setattr__(self, "_column", {t: i for i, t in enumerate(self.vocabulary)})

    def suggest(self, message: str, diff: str = "") -> Suggestion:
        """The type of a commit: by its files when none has code, or by what was learned.

        The corpus only has commits that touch code, so the model has nothing to say about
        a README or a lockfile. Nor is it safe to act on languages it never read, or on half
        a commit: the limit was measured with a message and a diff.
        """
        paths = Diff(diff).paths
        by_files = decided_by(paths)
        if by_files is not None:
            reason = "docs:all" if by_files == "docs" else "upkeep:all"
            shares = SHARES[by_files]
            sure = shares[by_files] >= RIGHT_ENOUGH
            return Suggestion(by_files, shares, sure, evidence=(reason,))
        learned = self.learned(message, diff)
        familiar = all(f"language:{language(path)}" in self._column for path in paths)
        whole = bool(message.strip() and paths)
        return replace(learned, sure=learned.sure and familiar and whole)

    def learned(self, message: str, diff: str = "") -> Suggestion:
        """What the weights say, whatever the files."""
        columns, values = self._vector(tokens(message, diff))
        pushes = self.weights[:, columns] * values
        score = self.intercept + pushes.sum(axis=1)
        probability = np.exp(score - score.max())
        probability /= probability.sum()
        best = int(probability.argmax())
        return Suggestion(
            label=LABELS[best],
            probabilities=dict(zip(LABELS, map(float, probability), strict=True)),
            sure=bool(probability[best] >= self.threshold),
            evidence=self._evidence(columns, pushes, best),
        )

    def _vector(self, found: list[str]) -> tuple[NDArray[np.int64], FloatArray]:
        counts = Counter(self._column[token] for token in found if token in self._column)
        columns = np.array(sorted(counts), dtype=np.int64)
        values = np.array([1 + math.log(counts[c]) for c in columns.tolist()]) * self.idf[columns]
        return columns, values / max(float(np.linalg.norm(values)), 1e-12)

    def _evidence(
        self, columns: NDArray[np.int64], pushes: FloatArray, best: int, top: int = 4
    ) -> tuple[str, ...]:
        """The tokens that favour the answer the most over the average type."""
        if not columns.size:
            return ()
        margin = pushes[best] - pushes.mean(axis=0)
        strongest = np.argsort(-margin)[:top]
        return tuple(self.vocabulary[columns[i]] for i in strongest if margin[i] > 0)

    def save(self, path: Path) -> None:
        meta = json.dumps({"labels": LABELS, "threshold": self.threshold, "origin": self.origin})
        with path.open("wb") as file:
            np.savez_compressed(
                file,
                vocabulary=np.frombuffer("\n".join(self.vocabulary).encode(), dtype=np.uint8),
                idf=self.idf.astype(np.float32),
                weights=self.weights.astype(np.float32),
                intercept=self.intercept.astype(np.float32),
                meta=np.frombuffer(meta.encode(), dtype=np.uint8),
            )

    @classmethod
    def load(cls, path: Path) -> Model:
        # Without pickle, opening a model never runs code from it.
        with np.load(path, allow_pickle=False) as stored:
            meta = json.loads(stored["meta"].tobytes())
            if tuple(meta["labels"]) != LABELS:
                raise ValueError(f"the model answers {meta['labels']}, not {LABELS}")
            return cls(
                vocabulary=tuple(stored["vocabulary"].tobytes().decode().split("\n")),
                idf=stored["idf"].astype(np.float64),
                weights=stored["weights"].astype(np.float64),
                intercept=stored["intercept"].astype(np.float64),
                threshold=meta["threshold"],
                origin=meta["origin"],
            )


@lru_cache(maxsize=1)
def default_model() -> Model:
    """The model that ships with the package."""
    return Model.load(Path(str(files("commit_type") / "model.npz")))
