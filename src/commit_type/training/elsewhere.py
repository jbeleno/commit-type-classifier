"""Try the tool on public repositories that are not in the corpus.

The corpus only holds commits that touch code in six languages. Real histories also have
documentation, lockfiles and languages the model never read, so its cross-validation says
little about them. Half of these repositories were looked at while designing the tool; the
other half were left aside and measured once, at the end.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from commit_type.audit import Reviewed, audit
from commit_type.diff import Diff
from commit_type.files import decided_by
from commit_type.git import Commit, history
from commit_type.labels import LABELS, read_declared
from commit_type.model import Model

LAST = 600

DESIGN = {
    "charmbracelet/bubbletea": "5fa601554ac54b88b389c6a313866229d1f07bac",
    "cocogitto/cocogitto": "d792717702f520f55fd6d71b162814b1919cea7d",
    "folke/lazy.nvim": "bd97f99410c0297f142a22fed82620876ac78a49",
    "go-kratos/kratos": "2ccf471139c3725af6c8fb71b7aef30ff119e148",
    "googleapis/release-please": "709df69c70609f7125b44a868e6a0298f512f054",
    "langchain-ai/langgraph": "b792412387b682fae4e5468f39e197d6bafccd52",
    "orhun/git-cliff": "39ddd9234954db36a1eedcba2233392c1d07b619",
    "vuejs/pinia": "963a3cf4ec8b32ab792c4434b909b0d3afa35a43",
}
FRESH = {
    "GoogleCloudPlatform/cloud-sql-proxy": "f3f4283a67fd9b0428137716ffddd8f8e16b2093",
    "conventional-changelog/commitlint": "0d6e3c12db7b05cc3526aab53f5692554a6fe660",
    "googleapis/python-storage": "ab4997ce0f7b85947e84b226bd0edf6d714a946a",
    "iamkun/dayjs": "5dbb6d880be9b4e86d34e5d8272776db3374f70b",
    "jdx/mise": "0390ac454c75d81dcb838089254506834998da1c",
    "litestar-org/litestar": "ea155a784108f680690ed0fdc3e123490832c144",
    "open-policy-agent/gatekeeper": "6b00df1fee32b78f5c9360c5d75a476d95063ab9",
    "vitest-dev/vitest": "6dcac14e55bd7143081a03f0d3fedf1c67d515e3",
}


@dataclass(frozen=True)
class Found:
    """``typed`` commits declare any type; ``known`` ones, a type the tool can answer."""

    repository: str
    sha: str
    typed: int
    known: int
    right: int
    most_common: int
    in_first_two: int
    acted: int
    acted_right: int


def measure(folder: Path, model: Model) -> dict[str, list[Found]]:
    return {
        name: [_measure_one(repository, sha, folder, model) for repository, sha in group.items()]
        for name, group in (("design", DESIGN), ("fresh", FRESH))
    }


def usual_types(folder: Path) -> dict[str, dict[str, float]]:
    """How often each type goes with the files that decide by themselves; see ``SHARES``."""
    shares: dict[str, list[dict[str, float]]] = {"chore": [], "docs": []}
    for repository, sha in DESIGN.items():
        commits = [
            (decided_by(Diff(commit.diff).paths), read_declared(commit.message).label)
            for commit in _history(repository, sha, folder)
        ]
        for decided, found in shares.items():
            counts = Counter(label for by_files, label in commits if by_files == decided and label)
            if counts:
                found.append({label: counts[label] / counts.total() for label in LABELS})
    return {
        decided: {label: sum(one[label] for one in found) / len(found) for label in LABELS}
        for decided, found in shares.items()
    }


def write(found: dict[str, list[Found]], docs: Path, package: Path) -> None:
    figures = {name: [asdict(one) for one in group] for name, group in found.items()}
    (package / "elsewhere.json").write_text(json.dumps(figures, indent=2) + "\n", "utf-8")
    (docs / "other-repositories.md").write_text(render(found), "utf-8")


def render(found: dict[str, list[Found]]) -> str:
    fresh, design = found["fresh"], found["design"]
    return f"""# On other repositories

Written by `uv run commit-type elsewhere`; not edited by hand.

The corpus only has commits that touch code in JavaScript, Python, PHP, Go, Ruby or Java. This is what happens with the latest {LAST} commits of public repositories that are not in it, which also change documentation, lockfiles and other languages. The type each author declared is hidden from the tool and compared with its answer.

**Left aside until the end.** On these eight, looked at only once, it agrees with the author **{_share(fresh, "right", "known"):.0%}** of the time; one of its first two answers is right {_share(fresh, "in_first_two", "known"):.0%}. When it is sure ({_share(fresh, "acted", "typed"):.0%} of the commits), it is right **{_share(fresh, "acted_right", "acted"):.0%}**. Those are totals; the repository matters a lot, and in {_beaten(fresh)} of the eight, answering always its most common type would have agreed more often.

{_table(fresh)}

**Used to design the tool.** The rules for commits without code came from looking at these, so their figures flatter it a little.

{_table(design)}

- *Agrees*: of the commits whose type it can answer. `build` and `ci` count as `chore`.
- *Always the same*: what answering that repository's most common type would get.
- *Sure*: share of all the commits with a type where the hook would write it by itself. *Right when sure* counts as mistakes the types it never answers, such as `perf`.
"""


def _table(group: list[Found]) -> str:
    rows = "\n".join(
        f"| [{one.repository}](https://github.com/{one.repository}/tree/{one.sha[:12]}) "
        f"| {one.typed} | {one.right / one.known:.0%} | {one.most_common / one.known:.0%} "
        f"| {one.acted / one.typed:.0%} | {one.acted_right / max(one.acted, 1):.0%} |"
        for one in group
    )
    head = (
        "| Repository | Commits with a type | Agrees | Always the same | Sure | Right when sure |"
    )
    return f"{head}\n|---|---|---|---|---|---|\n{rows}"


def _beaten(group: list[Found]) -> int:
    return sum(one.most_common > one.right for one in group)


def _share(group: list[Found], part: str, whole: str) -> float:
    return sum(getattr(one, part) for one in group) / sum(getattr(one, whole) for one in group)


def _measure_one(repository: str, sha: str, folder: Path, model: Model) -> Found:
    reviewed = _review(repository, sha, folder, model)
    known = [one for one in reviewed if one.comparable]

    def count(rows: list[Reviewed], test: Callable[[Reviewed], bool]) -> int:
        return sum(map(test, rows))

    return Found(
        repository=repository,
        sha=sha,
        typed=len(reviewed),
        known=len(known),
        right=count(known, lambda one: one.agrees),
        most_common=Counter(one.expected for one in known).most_common(1)[0][1],
        in_first_two=count(
            known, lambda one: one.agrees or one.expected == one.suggestion.runner_up
        ),
        acted=count(reviewed, lambda one: one.suggestion.sure),
        acted_right=count(reviewed, lambda one: one.suggestion.sure and one.agrees),
    )


def _review(repository: str, sha: str, folder: Path, model: Model) -> list[Reviewed]:
    commits = _history(repository, sha, folder)
    return [one for one in audit(commits, model).commits if one.declared]


def _history(repository: str, sha: str, folder: Path) -> list[Commit]:
    path = folder / repository.replace("/", "__")
    if not path.exists():
        _download(repository, sha, path)
    return history(path, LAST)


def _download(repository: str, sha: str, path: Path) -> None:
    def git(*arguments: str) -> None:
        subprocess.run(["git", "-C", str(path), *arguments], check=True, capture_output=True)

    path.mkdir(parents=True)
    git("init", "--quiet")
    git("fetch", "--depth", str(LAST + 1), f"https://github.com/{repository}", sha)
    git("update-ref", "HEAD", "FETCH_HEAD")
