"""A ``prepare-commit-msg`` hook that suggests the type and never blocks a commit."""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path

from commit_type.git import GitError, run, staged_diff
from commit_type.model import Model, Suggestion

NAME = "prepare-commit-msg"
_OURS = "# Installed by commit-type"
# With these sources the message was already decided by someone else.
_LEAVE_ALONE = {"merge", "squash", "commit"}
# While one of these exists, git is replaying commits that already have a message.
_REPLAYING = ("rebase-merge", "rebase-apply", "CHERRY_PICK_HEAD", "REVERT_HEAD")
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
    command = f'{shlex.quote(sys.executable)} -I -m commit_type hook run "$@"'
    if hook.exists() and _OURS not in hook.read_text(errors="replace"):
        raise HookError(f"{hook} already exists. Add this line to it:\n  {command} || true")
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(
        f"#!/bin/sh\n{_OURS}. To remove it: commit-type hook remove\n{command} || true\n"
    )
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
    """Edit the message git is about to use and return what to tell the user, if anything.

    With ``-m`` the type is written only when the model is sure. When an editor is about to
    open, the suggestion goes in as a comment, so the author decides.
    """
    if source in _LEAVE_ALONE or _is_replaying(repository):
        return None
    content = message_file.read_text(encoding="utf-8", errors="surrogateescape")
    comment = _comment_mark(repository)
    written = _written(content, comment)
    if _TAKEN.match(written):
        return None
    diff = staged_diff(repository)
    if not diff.strip() and not written:
        return None
    suggestion = model.suggest(written, diff)

    if source == "message":
        if not suggestion.sure:
            return f"{summary(suggestion)}; not sure enough to write it"
        content = f"{suggestion.label}: {content.lstrip()}"
        note = f"wrote {summary(suggestion)}; to change it: git commit --amend"
    elif _setting(repository, r"commit\.cleanup") in {"verbatim", "whitespace"}:
        # Git is told to keep the comments, so this one would end in the commit.
        return summary(suggestion)
    else:
        content = _with_comment(content, comment, f"commit-type: {summary(suggestion)}")
        note = None
    message_file.write_text(content, encoding="utf-8", errors="surrogateescape")
    return note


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
    mark = _setting(repository, r"core\.comment(char|string)")
    return "#" if mark in {"", "auto"} else mark


def _setting(repository: Path, name: str) -> str:
    """The value git would use, or nothing; ``name`` is a pattern."""
    try:
        found = run(repository, "config", "--get-regexp", f"^{name}$")
    except GitError:
        return ""
    return found.strip().splitlines()[-1].partition(" ")[2]


def _written(content: str, comment: str) -> str:
    """What the author has typed: no comments, nor the diff that ``commit -v`` appends."""
    lines: list[str] = []
    for line in content.splitlines():
        if _is_scissors(line, comment):
            break
        if not line.startswith(comment):
            lines.append(line)
    return "\n".join(lines).strip()


def _is_scissors(line: str, comment: str) -> bool:
    return line.startswith(comment) and " >8 " in line


def _with_comment(content: str, comment: str, text: str) -> str:
    """Put a comment above the ones git writes, leaving the first line free to type on."""
    lines = content.splitlines() or [""]
    first = next((i for i, line in enumerate(lines) if line.startswith(comment)), len(lines))
    if first < len(lines) and _is_scissors(lines[first], comment):
        # With commit.cleanup=scissors git discards only what is under this line.
        first += 1
    before = lines[:first] or [""]
    return "\n".join([*before, f"{comment} {text}", *lines[first:]]) + "\n"
