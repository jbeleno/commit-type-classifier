"""Read commits and staged changes by asking ``git``, whatever the user has configured."""

from __future__ import annotations

import secrets
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# The user's own settings must not change the shape of the diffs the model learned from.
_PLAIN_DIFF = (
    "--patch",
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--unified=3",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)


class GitError(RuntimeError):
    """``git`` could not answer; the message is its own explanation."""


@dataclass(frozen=True)
class Commit:
    sha: str
    message: str
    diff: str

    @property
    def subject(self) -> str:
        return self.message.partition("\n")[0]


def run(repository: Path, *arguments: str) -> str:
    command = ["git", "-C", str(repository), "-c", "core.quotePath=false", *arguments]
    try:
        done = subprocess.run(command, capture_output=True, check=False)
    except FileNotFoundError as error:
        raise GitError("git is not installed") from error
    if done.returncode:
        raise GitError(done.stderr.decode(errors="replace").strip() or "git failed")
    return done.stdout.decode(errors="replace")


def is_repository(folder: Path) -> bool:
    try:
        run(folder, "rev-parse", "--git-dir")
    except GitError:
        return False
    return True


def staged_diff(repository: Path) -> str:
    # Outside a repository, git diff takes its other meaning and answers with a page of options.
    run(repository, "rev-parse", "--git-dir")
    return run(repository, "diff", "--cached", *_PLAIN_DIFF)


def history(repository: Path, last: int) -> list[Commit]:
    """The latest commits, newest first, leaving merges out."""
    if not run(repository, "rev-list", "--all", "--max-count=1").strip():
        raise GitError("this repository has no commits yet")
    return list(_parse(*_log(repository, last)))


def _log(repository: Path, last: int) -> tuple[str, str]:
    # A mark that no diff can contain by accident separates one commit from the next.
    mark = secrets.token_hex(16)
    layout = f"--format={mark}%n%H%n%B%n{mark}"
    return mark, run(
        repository, "log", "--no-merges", f"--max-count={last}", layout, *_PLAIN_DIFF, "HEAD"
    )


def _parse(mark: str, output: str) -> Iterator[Commit]:
    parts = output.split(mark)[1:]
    for head, diff in zip(parts[::2], parts[1::2], strict=True):
        sha, _, message = head.strip("\n").partition("\n")
        yield Commit(sha, message.strip(), diff.strip("\n"))
