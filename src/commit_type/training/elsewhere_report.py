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
    over, over_right = (
        sum(getattr(one, name) for one in fresh) for name in ("over_limit", "over_limit_right")
    )
    beaten = sum(one.total.most_common > one.total.right for one in fresh)
    return f"""# On other repositories

Written by `uv run commit-type elsewhere`; not edited by hand.

The corpus only has commits that touch code in JavaScript, Python, PHP, Go, Ruby or Java. This is what happens with the latest {LAST} commits of public repositories that are not in it, which also change documentation, lockfiles and other languages. The type each author declared is hidden from the tool and compared with its answer.

**New to the tool.** On these eight, which had no part in building it, it agrees with the author **{total.right / total.known:.0%}** of the time; one of its first two answers is right {total.in_first_two / total.known:.0%}. The hook writes the type by itself in {total.acted / total.typed:.0%} of the commits, and is right in **{_share(total.acted_right, total.acted)}** of those. Those are totals; the repository matters a lot, and in {beaten} of the eight, answering always its most common type would have agreed more often.

{_table("Repository", {_link(one): one.total for one in fresh})}

**That total hides two very different things.** The hook only writes the type of commits with nothing but upkeep files, which a rule settles. Where there is code the model decides, and there it agrees {code.right / code.known:.0%} of the time, about the same as answering each repository's most common type ({code.most_common / code.known:.0%}), which you would have to know beforehand; always “fix” gets {code.fix / code.known:.0%}.

**Why it does not write with code.** On the corpus, a limit on the probability was enough to be right {RIGHT_ENOUGH:.0%} of the time ([evaluation](evaluation.md)). Here {_share(over, code.typed)} of the commits with code reach it, and it is right in {_share(over_right, over)} of those {over}. So with code the hook only suggests.

{_table("In those eight, what the commit changes and who settles it", {text: parts[name] for name, text in _WHO_SETTLES.items()})}

**Used to design the tool.** The rules for commits without code came from looking at these, so their figures flatter it a little.

{_table("Repository", {_link(one): one.total for one in design})}

- *Agrees*: of the commits whose type it can answer. `build` and `ci` count as `chore`.
- *Always the same*: what answering that repository's most common type would get.
- *Written*: share of all the commits with a type where the hook would write it by itself. *Right when written* counts as mistakes the types it never answers, such as `perf`.
"""


def _table(first: str, rows: dict[str, Counts]) -> str:
    head = f"| {first} | Commits with a type | Agrees | Always the same | Written | Right when written |"
    lines = [
        f"| {name} | {n.typed:,} | {n.right / n.known:.0%} | {n.most_common / n.known:.0%} "
        f"| {n.acted / n.typed:.0%} | {_share(n.acted_right, n.acted)} |"
        for name, n in rows.items()
        if n.known
    ]
    return "\n".join([head, "|---|---|---|---|---|---|", *lines])


def _link(one: Found) -> str:
    return f"[{one.repository}](https://github.com/{one.repository}/tree/{one.sha[:12]})"


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "–"


def _sum(group: Iterable[Counts]) -> Counts:
    rows = [asdict(one) for one in group]
    return Counts(**{part.name: sum(row[part.name] for row in rows) for part in fields(Counts)})
