"""What the chat can do: the only functions a language model is allowed to call."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from commit_type.audit import audit
from commit_type.git import GitError, history
from commit_type.model import Model
from commit_type.wording import describe

MAX_COMMITS = 200


@dataclass(frozen=True)
class Tool:
    """A function plus the description the language model reads to choose it."""

    description: str
    arguments: dict[str, tuple[str, str]]
    required: tuple[str, ...]
    run: Callable[..., dict[str, Any]]

    def schema(self, name: str) -> dict[str, Any]:
        properties = {
            argument: {"type": kind, "description": text}
            for argument, (kind, text) in self.arguments.items()
        }
        parameters = {
            "type": "object",
            "properties": properties,
            "required": list(self.required),
        }
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": self.description,
                "parameters": parameters,
            },
        }


def toolbox(model: Model) -> dict[str, Tool]:
    def classify_commit(message: str = "", diff: str = "") -> dict[str, Any]:
        found = model.suggest(str(message), str(diff))
        return {
            "type": found.label,
            "probabilities": {k: round(v, 2) for k, v in found.probabilities.items()},
            "sure": found.sure,
            "because": [describe(token) for token in found.evidence],
        }

    def audit_repository(path: str, last: int = 20) -> dict[str, Any]:
        count = max(1, min(int(last), MAX_COMMITS))
        result = audit(history(Path(path).expanduser(), count), model)
        return {
            "commits": len(result.commits),
            "suggested_types": result.suggested,
            "agreement_with_declared_types": result.agreement,
            "commits_without_type": result.without_type,
            "disagreements": [
                {
                    "sha": reviewed.commit.sha[:8],
                    "subject": reviewed.commit.subject,
                    "declared": reviewed.declared,
                    "suggested": reviewed.suggestion.label,
                }
                for reviewed in result.comparable
                if not reviewed.agrees
            ][:10],
        }

    return {
        "classify_commit": Tool(
            "Say the Conventional Commit type of one commit from its message and diff.",
            {"message": ("string", "The commit message"), "diff": ("string", "The unified diff")},
            (),
            classify_commit,
        ),
        "audit_repository": Tool(
            "Read the latest commits of a local Git repository and compare their types with "
            "the ones the classifier suggests.",
            {
                "path": ("string", "Folder of the repository"),
                "last": ("integer", f"How many commits, up to {MAX_COMMITS}. Default 20"),
            },
            ("path",),
            audit_repository,
        ),
    }


def call(tools: dict[str, Tool], name: str, arguments: Any) -> dict[str, Any]:
    """Run a tool, turning any mistake of the language model into an answer it can read."""
    if name not in tools:
        return {"error": f"there is no tool called {name}"}
    try:
        given = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        return tools[name].run(**given)
    except (GitError, TypeError, ValueError) as error:
        return {"error": str(error)}
