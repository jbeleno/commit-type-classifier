"""Say a token in words, for whoever asks why."""

from __future__ import annotations

_WHOLE = {
    "tests:all": "every file is a test",
    "tests:some": "some of the files are tests",
    "tests:none": "no file is a test",
    "docs:all": "every file is documentation",
    "docs:some": "some of the files are documentation",
    "docs:none": "no file is documentation",
    "upkeep:all": "every file is configuration, dependencies or CI",
    "creates:file": "it creates a file",
    "deletes:file": "it deletes a file",
    "language:none": "a file without extension",
    "+:<comment>": "it adds comments",
    "-:<comment>": "it removes comments",
    "balance:0": "it only removes lines",
    "balance:4": "it only adds lines",
}

_BY_KIND = {
    "first": "the message starts with “{}”",
    "word": "the message says “{}”",
    "pair": "the message says “{}”",
    "path": "“{}” in a file path",
    "language": "a .{} file",
    "+": "it adds “{}”",
    "-": "it removes “{}”",
}


def describe(token: str) -> str:
    if token in _WHOLE:
        return _WHOLE[token]
    kind, _, value = token.partition(":")
    if kind in _BY_KIND:
        return _BY_KIND[kind].format(value)
    if kind in {"added", "removed"}:
        size = int(value)
        return f"about {2**size - 1} lines {kind}" if size else f"no lines {kind}"
    if kind == "files":
        return f"{value} files or more" if value == "6" else f"{value} file(s) changed"
    return "similar amounts of lines added and removed"
