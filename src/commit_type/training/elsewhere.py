"""Try the tool on public repositories that are not in the corpus.

The corpus only holds commits that touch code in six languages. Real histories also have
documentation, lockfiles and languages the model never read, so its cross-validation says
little about them. Half of these repositories were looked at while designing the tool; the
other half had no part in it.
"""

from __future__ import annotations

import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from commit_type.audit import Reviewed, audit
from commit_type.diff import Diff
from commit_type.files import decided_by, language
from commit_type.git import Commit, history
from commit_type.labels import LABELS, read_declared
from commit_type.model import Model

LAST = 600
# Who settles the type: a rule, when no file has code, or the model.
PARTS = ("chore", "docs", "model")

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
class Counts:
    """``typed`` commits declare any type; ``known`` ones, a type the tool can answer."""

    typed: int
    known: int
    right: int
    most_common: int
    fix: int
    in_first_two: int
    acted: int
    acted_right: int


@dataclass(frozen=True)
class Found:
    """One repository, whole and by what settles the answer: a rule about files or the model.

    ``over_limit`` commits with code reach the limit that was enough on the corpus. The hook
    does not write them; they are counted to see whether it could.
    """

    repository: str
    sha: str
    total: Counts
    parts: dict[str, Counts]
    over_limit: int
    over_limit_right: int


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


def _measure_one(repository: str, sha: str, folder: Path, model: Model) -> Found:
    reviewed = _review(repository, sha, folder, model)
    parts: dict[str, list[Reviewed]] = {part: [] for part in PARTS}
    for one in reviewed:
        parts[decided_by(Diff(one.commit.diff).paths) or "model"].append(one)
    over = [one for one in parts["model"] if _reaches_limit(one, model)]
    return Found(
        repository=repository,
        sha=sha,
        total=_count(reviewed),
        parts={name: _count(part) for name, part in parts.items()},
        over_limit=len(over),
        over_limit_right=sum(one.agrees for one in over),
    )


def _reaches_limit(one: Reviewed, model: Model) -> bool:
    """That limit was set with a message and a diff, in the languages of the corpus."""
    paths = Diff(one.commit.diff).paths
    familiar = all(f"language:{language(path)}" in model.vocabulary for path in paths)
    whole = bool(read_declared(one.commit.message).text.strip() and paths)
    return whole and familiar and one.suggestion.probability >= model.threshold


def _count(reviewed: list[Reviewed]) -> Counts:
    known = [one for one in reviewed if one.comparable]
    declared = Counter(one.expected for one in known)
    return Counts(
        typed=len(reviewed),
        known=len(known),
        right=sum(one.agrees for one in known),
        most_common=max(declared.values(), default=0),
        fix=declared["fix"],
        in_first_two=sum(one.agrees or one.expected == one.suggestion.runner_up for one in known),
        acted=sum(one.suggestion.sure for one in reviewed),
        acted_right=sum(one.suggestion.sure and one.agrees for one in reviewed),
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
