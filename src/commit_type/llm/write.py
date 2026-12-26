"""Draft a commit message: the language model writes the words, the classifier the type.

In the comparison under ``experiments/`` the best local model chose the author's type in
18 of 50 commits, well below what the classifier gets from the same diff.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from commit_type.llm.ollama import Ollama, OllamaError
from commit_type.model import Model, Suggestion

MAX_DIFF = 6000
MAX_SUBJECT = 72

_INSTRUCTIONS = (
    "You write the subject line of Git commits. Answer only with a JSON object "
    '{"scope": str, "subject": str}. subject: what the change does, imperative mood, lower case, '
    "under 60 characters, no final period, no type such as fix or feat. "
    "scope: the module it touches in one word, or an empty string."
)


@dataclass(frozen=True)
class Draft:
    message: str
    suggestion: Suggestion


def draft_message(diff: str, ollama: Ollama, llm: str, model: Model) -> Draft:
    if not diff.strip():
        raise ValueError("there is no diff to describe")
    cut = diff if len(diff) <= MAX_DIFF else diff[:MAX_DIFF] + "\n[the rest is cut]"
    answer = ollama.chat(
        llm,
        [
            {"role": "system", "content": _INSTRUCTIONS},
            {"role": "user", "content": f"```diff\n{cut}\n```"},
        ],
        as_json=True,
    )
    scope, subject = _read(answer.get("content", ""))
    suggestion = model.suggest(subject, diff)
    label = suggestion.label + (f"({scope})" if scope else "")
    return Draft(f"{label}: {subject}", suggestion)


def _read(content: str) -> tuple[str, str]:
    try:
        found = json.loads(content)
        subject = " ".join(str(found["subject"]).split()).rstrip(".")
        scope = "".join(str(found.get("scope") or "").split())
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
        raise OllamaError("the model did not answer with a subject; try a larger one") from error
    if not subject:
        raise OllamaError("the model answered with an empty subject; try a larger one")
    return scope, subject[:MAX_SUBJECT]
