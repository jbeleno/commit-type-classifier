"""Take the declared type out of a commit message and count what its diff changes."""
from __future__ import annotations

import re

CONV_PREFIX_RE = re.compile(
    r"^\s*(?P<type>feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)"
    r"(?:\([^)]*\))?(?P<bang>!)?\s*:\s*(?P<rest>.+)",
    re.IGNORECASE | re.DOTALL,
)

MAX_DIFF_CHARS = 4000
MAX_MESSAGE_CHARS = 500


def extract_label(message: str) -> str | None:
    if not isinstance(message, str) or not message.strip():
        return None
    first_line = message.strip().splitlines()[0]
    m = CONV_PREFIX_RE.match(first_line)
    if not m:
        return None
    return m.group("type").lower()


def strip_prefix(message: str) -> str:
    if not isinstance(message, str):
        return ""
    first_line, *rest = message.strip().splitlines()
    m = CONV_PREFIX_RE.match(first_line)
    if m:
        first_line = m.group("rest").strip()
    cleaned = "\n".join([first_line, *rest]).strip()
    return cleaned[:MAX_MESSAGE_CHARS]


def diff_to_text_and_features(diff: object) -> tuple[str, int, int, int]:
    """Return (truncated_diff_text, files_changed, lines_added, lines_removed)."""
    text = _normalize_diff(diff)
    if not text:
        return "", 0, 0, 0
    lines_added = sum(
        1 for line in text.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    lines_removed = sum(
        1 for line in text.splitlines() if line.startswith("-") and not line.startswith("---")
    )
    files_changed = sum(1 for line in text.splitlines() if line.startswith("diff --git"))
    files_changed = max(files_changed, 1) if text else 0
    return text[:MAX_DIFF_CHARS], files_changed, lines_added, lines_removed


def _normalize_diff(diff: object) -> str:
    if isinstance(diff, str):
        return diff
    if isinstance(diff, list):
        # CommitChronicle stores diffs as list[dict]
        parts: list[str] = []
        for mod in diff:
            if isinstance(mod, dict):
                old_p = mod.get("old_path") or mod.get("filename") or ""
                new_p = mod.get("new_path") or mod.get("filename") or ""
                parts.append(f"diff --git a/{old_p} b/{new_p}")
                body = mod.get("diff") or mod.get("patch") or ""
                if body:
                    parts.append(str(body))
        return "\n".join(parts)
    return ""
