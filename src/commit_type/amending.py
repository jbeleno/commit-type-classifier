"""Whether the commit being made is an ``--amend``, which git does not tell its hooks.

It matters because what is staged is then only a part of the commit.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

_PROC = Path("/proc")


def amending() -> bool | None:
    """Read it from the ``git commit`` that runs this hook; ``None`` when it cannot be seen."""
    pid = os.getppid()
    while pid > 0:
        found = _from_ps(pid) or _from_proc(pid)
        if found is None:
            return None
        pid, words = found
        if _is_commit(words):
            # Git takes any beginning that no other option has.
            return any(len(word) > 3 and "--amend".startswith(word) for word in words)
    return None


def _is_commit(words: list[str]) -> bool:
    program = words[0].rpartition("/")[2] if words else ""
    return program == "git-commit" or (program == "git" and "commit" in words)


def _from_ps(pid: int) -> tuple[int, list[str]] | None:
    """The parent of a process and its command, where a message is cut into words as well."""
    try:
        done = subprocess.run(
            ["ps", "-ww", "-o", "ppid=", "-o", "args=", "-p", str(pid)],
            check=True,
            capture_output=True,
        )
        parent, *words = done.stdout.decode(errors="replace").split()
        return int(parent), words
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _from_proc(pid: int) -> tuple[int, list[str]] | None:
    """The same on a Linux without ``ps``, or with one that lacks those options."""
    try:
        words = (_PROC / str(pid) / "cmdline").read_bytes().decode(errors="replace").split("\0")
        parent = re.search(r"^PPid:\s*(\d+)", (_PROC / str(pid) / "status").read_text(), re.M)
    except OSError:
        return None
    return (int(parent[1]), words) if parent else None
