"""Compare the model with the types a repository already declares.

Whoever wants to use the model gets a measurement on their own history first, which is
worth more than any figure in this project's report.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from commit_type.git import Commit
from commit_type.labels import LABELS, read_declared
from commit_type.model import Model, Suggestion


@dataclass(frozen=True)
class Reviewed:
    """``declared`` is what the author wrote; ``expected``, the answer that agrees with it."""

    commit: Commit
    declared: str | None
    expected: str | None
    suggestion: Suggestion

    @property
    def comparable(self) -> bool:
        """Whether the author used a type that the model can answer."""
        return self.expected is not None

    @property
    def agrees(self) -> bool:
        return self.expected == self.suggestion.label


@dataclass(frozen=True)
class Audit:
    commits: tuple[Reviewed, ...]

    @property
    def comparable(self) -> list[Reviewed]:
        return [reviewed for reviewed in self.commits if reviewed.comparable]

    @property
    def agreement(self) -> float | None:
        """Share of comparable commits where both say the same; ``None`` without any."""
        return _share(self.comparable)

    @property
    def sure(self) -> list[Reviewed]:
        """Where the hook writes the type if there is none, also over one it never answers."""
        return [one for one in self.commits if one.declared and one.suggestion.sure]

    @property
    def agreement_when_sure(self) -> float | None:
        return _share(self.sure)

    @property
    def always_most_common(self) -> float | None:
        """What always answering the most used type would get here: the figure to beat."""
        counts = Counter(reviewed.expected for reviewed in self.comparable)
        return counts.most_common(1)[0][1] / counts.total() if counts else None

    @property
    def suggested(self) -> dict[str, int]:
        counts = Counter(reviewed.suggestion.label for reviewed in self.commits)
        return {label: counts[label] for label in LABELS}

    @property
    def without_type(self) -> int:
        return sum(reviewed.declared is None for reviewed in self.commits)

    @property
    def unknown_type(self) -> int:
        """Commits with a type the model never answers, such as ``perf``."""
        return len(self.commits) - len(self.comparable) - self.without_type


def audit(commits: Iterable[Commit], model: Model) -> Audit:
    return Audit(tuple(_review(commit, model) for commit in commits))


def _review(commit: Commit, model: Model) -> Reviewed:
    declared = read_declared(commit.message)
    suggestion = model.suggest(declared.text, commit.diff)
    return Reviewed(commit, declared.type, declared.label, suggestion)


def _share(reviewed: list[Reviewed]) -> float | None:
    return sum(r.agrees for r in reviewed) / len(reviewed) if reviewed else None


def describe_audit(result: Audit) -> str:
    lines = [
        f"{len(result.commits)} commits: {result.without_type} without a type, "
        f"{result.unknown_type} with one the model does not know."
    ]
    if result.agreement is not None and result.always_most_common is not None:
        lines.append(
            f"Where both answer ({len(result.comparable)}), they agree {result.agreement:.0%} "
            f"of the time. Always saying the most common type would get "
            f"{result.always_most_common:.0%}."
        )
    if result.agreement_when_sure is not None:
        lines.append(
            f"Where the hook writes the type by itself ({len(result.sure)}), "
            f"they agree {result.agreement_when_sure:.0%}."
        )
    return "\n".join(lines)
