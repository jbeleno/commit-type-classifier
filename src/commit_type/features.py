"""Turn a commit into tokens a person can read, such as ``path:test`` or ``+:return``.

Training and serving both call ``tokens``: there is no second copy of this logic that
could drift apart from the first.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable

from commit_type.diff import Diff
from commit_type.files import is_doc, is_test, language
from commit_type.labels import without_types

# The longest diff of the corpus has 2,613 characters; beyond this, a big commit would
# drown its own message in code words.
MAX_CODE_CHARACTERS = 4000
# Largest power of two of changed lines that the corpus has enough examples of.
MAX_SIZE = 5

_WORD = re.compile(r"[a-z]+", re.IGNORECASE)
_NAME = re.compile(r"[A-Za-z_]{2,}")
_NAME_PART = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
_COMMENT = ("#", "//", "/*", "*", '"""')


def tokens(message: str, diff: str) -> list[str]:
    found = _message(message)
    if diff.strip():
        parsed = Diff(diff)
        found += _paths(parsed) + _shape(parsed) + _code("+", parsed.added)
        found += _code("-", parsed.removed)
    return found


def _message(message: str) -> list[str]:
    words = [word.lower() for word in _WORD.findall(without_types(message))]
    if not words:
        return []
    pairs = [f"pair:{a} {b}" for a, b in itertools.pairwise(words)]
    return [f"first:{words[0]}", *(f"word:{word}" for word in words), *pairs]


def _paths(diff: Diff) -> list[str]:
    if not diff.paths:
        return []
    found = []
    for path in diff.paths:
        found.append(f"language:{language(path)}")
        found += sorted({f"path:{part.lower()}" for part in _NAME_PART.findall(path)})
    return [
        *found,
        f"tests:{_share(diff.paths, is_test)}",
        f"docs:{_share(diff.paths, is_doc)}",
        f"files:{min(len(diff.paths), 6)}",
    ]


def _shape(diff: Diff) -> list[str]:
    added, removed = len(diff.added), len(diff.removed)
    found = [f"added:{_size(added)}", f"removed:{_size(removed)}"]
    if added + removed:
        found.append(f"balance:{round(4 * added / (added + removed))}")
    if diff.creates_files:
        found.append("creates:file")
    if diff.deletes_files:
        found.append("deletes:file")
    return found


def _code(sign: str, lines: list[str]) -> list[str]:
    found = []
    budget = MAX_CODE_CHARACTERS
    for line in lines:
        budget -= len(line)
        if budget < 0:
            break
        found += [f"{sign}:{name.lower()}" for name in _NAME.findall(line)]
        if line.strip().startswith(_COMMENT):
            found.append(f"{sign}:<comment>")
    return found


def _share(paths: list[str], matches: Callable[[str], bool]) -> str:
    count = sum(map(matches, paths))
    return "all" if count == len(paths) else "some" if count else "none"


def _size(lines: int) -> int:
    return min((lines + 1).bit_length() - 1, MAX_SIZE)
