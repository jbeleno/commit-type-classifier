"""Write the evaluation: a page for people and a JSON for the demo and the tests."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from commit_type.files import RIGHT_ENOUGH
from commit_type.labels import LABELS
from commit_type.training.candidates import SERVED
from commit_type.training.charts import draw_all
from commit_type.training.evaluation import Evaluation
from commit_type.training.metrics import Interval


def write(evaluation: Evaluation, folder: Path, metrics: Path) -> None:
    draw_all(evaluation, folder / "img")
    figures = json.dumps(_rounded(asdict(evaluation)), indent=2, ensure_ascii=False)
    metrics.write_text(figures + "\n", encoding="utf-8")
    (folder / "evaluation.md").write_text(render(evaluation), encoding="utf-8")


def render(evaluation: Evaluation) -> str:
    sections = (_summary, _comparison, _types, _acting, _groups)
    return "\n\n".join(section(evaluation) for section in sections) + "\n"


def _summary(evaluation: Evaluation) -> str:
    served = evaluation.model(SERVED)
    return f"""# Evaluation

Written by `uv run commit-type reproduce`; not edited by hand.

On {evaluation.commits:,} commits from {evaluation.projects:,} projects, the model says the same type as the author **{served.accuracy.value:.1%}** of the time [{served.accuracy.low:.1%} to {served.accuracy.high:.1%}]. The right type is one of its first two {served.top_two:.0%} of the time.

Upkeep commits (`build`, `chore` and `ci`) count as one type, `chore`. The corpus only has commits that touch code; how the tool does with whole repositories is in [other-repositories.md](other-repositories.md).

Every commit is judged by a model that never saw its project. Settings are chosen in an inner cross-validation, also by project. Brackets are 95 % bootstrap intervals that resample whole projects."""


def _comparison(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {f'**{m.label}**' if m.key == SERVED else m.label} | {_percent(m.accuracy)} "
        f"| {_decimal(m.macro_f1)} | {m.top_two:.1%} | {m.log_loss:.3f} |"
        for m in evaluation.models
    )
    gain = evaluation.gain_over_published
    return f"""## Comparison

![Right answers of each model](img/comparison.svg)

| Model | Accuracy | Macro-F1 | In its first two | Log loss |
|---|---|---|---|---|
{rows}

- Against the first published model, the served one gains {100 * gain.value:.1f} points of accuracy [{100 * gain.low:.1f} to {100 * gain.high:.1f}]. The published one weighs every type the same, so it finds more of the rare ones (better macro-F1) and is wrong more often.
- On the task as it was first published, five types and {evaluation.first_five.commits:,} commits, the first model gets {evaluation.first_five.published:.1%} on projects it never saw, not the 70.9% it announced; the served one, {evaluation.first_five.served:.1%}.
- With a random split, where the projects of the test are also in training, the served model would show {evaluation.seen_projects_accuracy:.1%}. The difference is what it learns about the projects, not about the commits.
- With the diff alone, before there is a message, it is right {evaluation.diff_only_accuracy:.1%} of the time."""


def _types(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| `{t.label}` | {t.commits:,} | {t.precision:.0%} | {t.recall:.0%} | {t.f1:.2f} |"
        for t in evaluation.types
    )
    header = " | ".join(f"`{label}`" for label in LABELS)
    confusion = "\n".join(
        f"| `{label}` | " + " | ".join(f"{n / max(sum(row), 1):.0%}" for n in row) + " |"
        for label, row in zip(LABELS, evaluation.confusion, strict=True)
    )
    return f"""## Type by type

“Right when said” is the share of its answers that match the author; “found”, the share of the author's that it finds.

| Type | Commits | Right when said | Found | F1 |
|---|---|---|---|---|
{rows}

What it says (columns) for each type declared by the author (rows):

| | {header} |
|---|{"---|" * len(LABELS)}
{confusion}"""


def _acting(evaluation: Evaluation) -> str:
    acting = evaluation.acting
    return f"""## Could it act by itself?

With code, the hook only suggests. This is what it would get if it wrote the type from some probability on. To be right {RIGHT_ENOUGH:.0%} of the time, which is a choice, the limit is {acting.threshold:.0%}: with limits chosen on other folds, {acting.share:.0%} of the commits reach it, and it is right on {acting.precision:.1%} of them. In [other repositories](other-repositories.md) that limit is not enough, and that is why it does not write.

![Right answers against commits answered](img/coverage.svg)

Its probabilities are off by {100 * evaluation.calibration_error:.1f} points on average."""


def _groups(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {g.kind} | {g.name} | {g.commits:,} | {g.accuracy:.1%} | {g.always_most_common:.1%} |"
        for g in evaluation.groups
        if g.commits >= 300
    )
    return f"""## Where it fails

“Always the same” is what answering the most common type of that group would get. Groups with fewer than 300 commits are left out.

| | Group | Commits | Accuracy | Always the same |
|---|---|---|---|---|
{rows}"""


def _percent(found: Interval) -> str:
    return f"{found.value:.1%} [{found.low:.1%} to {found.high:.1%}]"


def _decimal(found: Interval) -> str:
    return f"{found.value:.3f} [{found.low:.3f} to {found.high:.3f}]"


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(item) for item in value]
    return value
