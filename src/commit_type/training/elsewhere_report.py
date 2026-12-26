"""Write down what happened on other repositories: a page for people and a JSON for the demo."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, fields
from pathlib import Path

from commit_type.files import RIGHT_ENOUGH
from commit_type.training.elsewhere import LAST, Counts, Found

_WHO_SETTLES = {
    "chore": "Only upkeep, such as lockfiles and CI: a rule",
    "docs": "Only documentation: a rule",
    "model": "Code, alone or with other files: the model",
}


def write(found: dict[str, list[Found]], docs: Path, package: Path) -> None:
    figures = {name: [asdict(one) for one in group] for name, group in found.items()}
    (package / "elsewhere.json").write_text(json.dumps(figures, indent=2) + "\n", "utf-8")
    (docs / "other-repositories.md").write_text(render(found), "utf-8")


def render(found: dict[str, list[Found]]) -> str:
    fresh, design = found["fresh"], found["design"]
    total = _sum(one.total for one in fresh)
    parts = {name: _sum(one.parts[name] for one in fresh) for name in _WHO_SETTLES}
    code = parts["model"]
    beaten = sum(one.total.most_common > one.total.right for one in fresh)
    return f"""# On other repositories

Written by `uv run commit-type elsewhere`; not edited by hand.

The corpus only has commits that touch code in JavaScript, Python, PHP, Go, Ruby or Java. This is what happens with the latest {LAST} commits of public repositories that are not in it, which also change documentation, lockfiles and other languages. The type each author declared is hidden from the tool and compared with its answer.

**Left aside until the end.** On these eight, which had no part in building the tool, it agrees with the author **{total.right / total.known:.0%}** of the time; one of its first two answers is right {total.in_first_two / total.known:.0%}. When it is sure ({total.acted / total.typed:.0%} of the commits), it is right **{_right_when_sure(total)}**. Those are totals; the repository matters a lot, and in {beaten} of the eight, answering always its most common type would have agreed more often.

{_table("Repository", {_link(one): one.total for one in fresh})}

**That total hides two very different things.** Most of the sure answers are for commits without code, which a rule settles. Where there is code the model decides, and there it agrees {code.right / code.known:.0%} of the time, about the same as answering each repository's most common type ({code.most_common / code.known:.0%}), which you would have to know beforehand; always “fix” gets {code.fix / code.known:.0%}. It is sure of only {code.acted / code.typed:.0%} of them, and right in {_right_when_sure(code)} of those {code.acted}, when the aim is {RIGHT_ENOUGH:.0%}.

{_table("In those eight, what the commit changes and who settles it", {text: parts[name] for name, text in _WHO_SETTLES.items()})}

**Used to design the tool.** The rules for commits without code came from looking at these, so their figures flatter it a little.

{_table("Repository", {_link(one): one.total for one in design})}

- *Agrees*: of the commits whose type it can answer. `build` and `ci` count as `chore`.
- *Always the same*: what answering that repository's most common type would get.
- *Sure*: share of all the commits with a type where the hook would write it by itself. *Right when sure* counts as mistakes the types it never answers, such as `perf`.
"""


def _table(first: str, rows: dict[str, Counts]) -> str:
    head = f"| {first} | Commits with a type | Agrees | Always the same | Sure | Right when sure |"
    lines = [
        f"| {name} | {n.typed:,} | {n.right / n.known:.0%} | {n.most_common / n.known:.0%} "
        f"| {n.acted / n.typed:.0%} | {_right_when_sure(n)} |"
        for name, n in rows.items()
        if n.known
    ]
    return "\n".join([head, "|---|---|---|---|---|---|", *lines])


def _link(one: Found) -> str:
    return f"[{one.repository}](https://github.com/{one.repository}/tree/{one.sha[:12]})"


def _right_when_sure(counts: Counts) -> str:
    return f"{counts.acted_right / counts.acted:.0%}" if counts.acted else "–"


def _sum(group: Iterable[Counts]) -> Counts:
    rows = [asdict(one) for one in group]
    return Counts(**{part.name: sum(row[part.name] for row in rows) for part in fields(Counts)})
