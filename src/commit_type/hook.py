"""A ``prepare-commit-msg`` hook that never blocks a commit.

It writes the type when a rule about the files settles it. With code, it only suggests.
"""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path

from commit_type.amending import amending
from commit_type.git import GitError, run, staged_diff
from commit_type.model import Model, Suggestion

NAME = "prepare-commit-msg"
_OURS = "# Installed by commit-type"
# With these sources the message was already decided by someone else.
_LEAVE_ALONE = {"merge", "squash", "commit"}
# While one of these exists, git is joining or replaying commits that already have a message.
_REPLAYING = ("rebase-merge", "rebase-apply", "CHERRY_PICK_HEAD", "REVERT_HEAD", "MERGE_HEAD")
# Beginnings with a meaning of their own: rebase looks for "fixup!", and some teams write
# "deps:", "net/http:" or an emoji.
_TAKEN = re.compile(
    r"""(fixup|squash|amend)!\ |Revert\ "|[^\w\n]*+[\w./-]++(\([^)\n]*\))?!?\ *:""", re.X
)


class HookError(RuntimeError):
    """The hook cannot be installed or removed without losing something."""


def path_in(repository: Path) -> Path:
    """Where git looks for the hook, honouring ``core.hooksPath`` and worktrees."""
    return repository / run(repository, "rev-parse", "--git-path", f"hooks/{NAME}").strip()


def install(repository: Path) -> Path:
    hook = path_in(repository)
    # Isolated: Python would otherwise import a json.py of the repository before its own.
    command = f'{shlex.quote(sys.executable)} -I -m commit_type hook run "$@" || true'
    if hook.exists() and _OURS not in hook.read_text(errors="replace"):
        raise HookError(f"{hook} already exists. Add this line to it:\n  {command}")
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(f"#!/bin/sh\n{_OURS}. To remove it: commit-type hook remove\n{command}\n")
    hook.chmod(0o755)
    return hook


def remove(repository: Path) -> Path:
    hook = path_in(repository)
    if not hook.exists():
        raise HookError("there is no hook to remove")
    if _OURS not in hook.read_text(errors="replace"):
        raise HookError(f"{hook} was not installed by commit-type; it stays")
    hook.unlink()
    return hook


def prepare(repository: Path, message_file: Path, source: str, model: Model) -> str | None:
    """Return what to tell the user, if anything, writing the type when a rule settles it.

    A suggestion never goes into the message, not even as a comment: git keeps those with
    some values of ``--cleanup``, which the hook cannot see.
    """
    if source in _LEAVE_ALONE or _is_replaying(repository):
        return None
    content = message_file.read_text(encoding="utf-8", errors="surrogateescape")
    written = _written(content, _comment_mark(repository))
    if _TAKEN.match(written):
        return None
    amends = amending() if source == "message" else False
    # If the message talks about it, that may be all there is: suggest, but do not write.
    if amends and "--amend" not in content:
        return None
    diff = staged_diff(repository)
    if not diff.strip() and not written:
        return None
    suggestion = model.suggest(written, diff)
    if not (suggestion.sure and written and source == "message" and amends is False):
        return f"maybe {summary(suggestion)}; your message stays as you write it"
    content = f"{suggestion.label}: {content.lstrip()}"
    message_file.write_text(content, encoding="utf-8", errors="surrogateescape")
    return f"wrote {summary(suggestion)}; to change it: git commit --amend"


def summary(suggestion: Suggestion) -> str:
    second = suggestion.runner_up
    return (
        f"{suggestion.label} ({suggestion.probability:.0%}), "
        f"then {second} ({suggestion.probabilities[second]:.0%})"
    )


def _is_replaying(repository: Path) -> bool:
    return any(
        (repository / run(repository, "rev-parse", "--git-path", name).strip()).exists()
        for name in _REPLAYING
    )


def _comment_mark(repository: Path) -> str:
    try:
        found = run(repository, "config", "--get-regexp", r"^core\.comment(char|string)$")
    except GitError:
        return "#"
    mark = found.strip().splitlines()[-1].partition(" ")[2]
    return "#" if mark in {"", "auto"} else mark


def _written(content: str, comment: str) -> str:
    """What the author has typed: no comments, nor the diff that ``commit -v`` appends."""
    lines: list[str] = []
    for line in content.splitlines():
        if line.startswith(comment):
            if " >8 " in line:
                break
        else:
            lines.append(line)
    return "\n".join(lines).strip()
