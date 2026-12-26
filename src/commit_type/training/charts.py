"""The two figures of the report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("svg")

import matplotlib.pyplot as plt

from commit_type.files import RIGHT_ENOUGH
from commit_type.training.candidates import SERVED
from commit_type.training.evaluation import Evaluation

# A fixed salt and no date make the same figures give the same file.
_STYLE: Any = {
    "svg.hashsalt": "commit-type",
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
_ACCENT, _MUTED, _INK = "#0b6e99", "#b8c4cc", "#1f2933"


def draw_all(evaluation: Evaluation, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(_STYLE):
        _comparison(evaluation, folder / "comparison.svg")
        _coverage(evaluation, folder / "coverage.svg")


def _comparison(evaluation: Evaluation, path: Path) -> None:
    models = evaluation.models[::-1]
    values = [model.accuracy.value for model in models]
    spread = [
        [model.accuracy.value - model.accuracy.low for model in models],
        [model.accuracy.high - model.accuracy.value for model in models],
    ]
    figure, axes = plt.subplots(figsize=(7.2, 2.9))
    colours = [_ACCENT if model.key == SERVED else _MUTED for model in models]
    axes.barh([model.label for model in models], values, xerr=spread, color=colours, ecolor=_INK)
    for row, model in enumerate(models):
        axes.text(model.accuracy.high + 0.01, row, f"{model.accuracy.value:.1%}", va="center")
    axes.set_xlim(0, 1)
    axes.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    axes.set_xlabel("Right answers on projects never seen")
    _save(figure, path)


def _coverage(evaluation: Evaluation, path: Path) -> None:
    shares, precision = zip(*evaluation.curve, strict=True)
    figure, axes = plt.subplots(figsize=(7.2, 3.2))
    axes.plot(shares, precision, color=_ACCENT, linewidth=2.5)
    acting = evaluation.acting
    axes.plot([acting.share], [acting.precision], "o", color=_INK)
    axes.annotate(
        f"from a probability of {acting.threshold:.0%}:\n"
        f"{acting.share:.0%} of commits, {acting.precision:.0%} right",
        (acting.share, acting.precision),
        (12, 10),
        textcoords="offset points",
    )
    axes.set_xlim(0, 1)
    axes.set_ylim(min(0.6, *precision), 1)
    axes.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    axes.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    axes.set_xlabel("Commits answered, surest first")
    axes.set_ylabel("Right answers")
    axes.axhline(RIGHT_ENOUGH, color=_MUTED, linewidth=1, zorder=0)
    _save(figure, path)


def _save(figure: Any, path: Path) -> None:
    figure.savefig(path, metadata={"Date": None}, bbox_inches="tight")
    plt.close(figure)
