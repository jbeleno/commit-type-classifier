"""The types this project knows, and how they are written in a commit message."""

from __future__ import annotations

import re
from dataclasses import dataclass

LABELS: tuple[str, ...] = ("feat", "fix", "docs", "refactor", "test", "chore")

MEANING: dict[str, str] = {
    "feat": "new behaviour for the user",
    "fix": "something broken now works",
    "docs": "documentation only",
    "refactor": "same behaviour, different code",
    "test": "tests only",
    "chore": "dependencies, builds and CI",
}

# Two finer names for upkeep: whoever writes them and whoever writes ``chore`` agree.
_AS_CHORE: tuple[str, ...] = ("build", "ci")
# Types that exist but have too few examples in the corpus to be learned.
OTHER_TYPES: tuple[str, ...] = ("perf", "revert", "style")

_ANY_TYPE = "|".join(LABELS + _AS_CHORE + OTHER_TYPES)
_PREFIX = re.compile(rf"\s*({_ANY_TYPE})(?:\(([^)\n]*)\))?!?\s*:\s*", re.IGNORECASE)
_PREFIX_IN_ANY_LINE = re.compile(
    rf"^[^\w\n]*(?:{_ANY_TYPE})(?:\([^)\n]*\))?!?\s*:\s*", re.IGNORECASE | re.MULTILINE
)


@dataclass(frozen=True)
class Declared:
    """What the author wrote: the type, if there is one, and the rest of the message."""

    type: str | None
    text: str

    @property
    def label(self) -> str | None:
        """The one of ``LABELS`` it corresponds to, if the model can answer it."""
        label = "chore" if self.type in _AS_CHORE else self.type
        return label if label in LABELS else None


def read_declared(message: str) -> Declared:
    """Split ``fix(cart): handle empty`` into its type and its text."""
    found = _PREFIX.match(message)
    if found is None:
        return Declared(None, message.strip())
    return Declared(found[1].lower(), message[found.end() :].strip())


def without_types(message: str) -> str:
    """Remove the prefix of every line: squashed commits repeat it in the body."""
    return _PREFIX_IN_ANY_LINE.sub("", message)
