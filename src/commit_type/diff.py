"""The facts of a unified diff that say something about the kind of change."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

_HEADER = re.compile(r"^diff --git (?:a/.*?|/dev/null) b/(.+)$")


@dataclass(frozen=True)
class Diff:
    text: str

    @cached_property
    def _lines(self) -> list[str]:
        return self.text.splitlines()

    @cached_property
    def paths(self) -> list[str]:
        return [found[1] for line in self._lines if (found := _HEADER.match(line))]

    @cached_property
    def added(self) -> list[str]:
        return [x[1:] for x in self._lines if x.startswith("+") and not x.startswith("+++")]

    @cached_property
    def removed(self) -> list[str]:
        return [x[1:] for x in self._lines if x.startswith("-") and not x.startswith("---")]

    @cached_property
    def creates_files(self) -> bool:
        return any(line.startswith("new file mode") for line in self._lines)

    @cached_property
    def deletes_files(self) -> bool:
        return any(line.startswith("deleted file mode") for line in self._lines)
