"""A conversation where a local language model decides which tool answers each question."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from commit_type.llm.ollama import Ollama, OllamaError
from commit_type.llm.tools import Tool, call

MAX_STEPS = 6

_INSTRUCTIONS = (
    "You help with the Git commits of the user. To classify a commit or look at a repository, "
    "call a tool: never guess. The user already sees the result of each tool, so answer with one "
    "to three short sentences about what stands out. The classifier is wrong about one time in "
    "three; unless it is sure, say that it is only a suggestion."
)


@dataclass(frozen=True)
class Step:
    """Something to show: words of either side, or a tool with its result."""

    role: str
    text: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None


@dataclass
class Conversation:
    ollama: Ollama
    llm: str
    tools: dict[str, Tool]
    messages: list[dict[str, Any]] = field(default_factory=list)

    def ask(self, question: str) -> list[Step]:
        """Answer a question, running as many tools as the model asks for within a limit."""
        if not self.messages:
            self.messages.append({"role": "system", "content": _INSTRUCTIONS})
        before = len(self.messages)
        self.messages.append({"role": "user", "content": question})
        try:
            return self._answer()
        except OllamaError:
            # The question can be asked again without the model reading it twice.
            del self.messages[before:]
            raise

    def _answer(self) -> list[Step]:
        schemas = [tool.schema(name) for name, tool in self.tools.items()]
        steps: list[Step] = []
        for _ in range(MAX_STEPS):
            answer = self.ollama.chat(self.llm, self.messages, tools=schemas)
            calls = answer.get("tool_calls") or self._calls_written_as_text(answer)
            if not calls:
                text = answer.get("content", "").strip()
                self.messages.append({"role": "assistant", "content": text})
                return [*steps, Step("assistant", text)]
            self.messages.append({"role": "assistant", "content": "", "tool_calls": calls})
            steps += [self._run(wanted["function"]) for wanted in calls]
        return [*steps, Step("assistant", "I stopped: too many steps without an answer.")]

    def _run(self, wanted: dict[str, Any]) -> Step:
        name, arguments = wanted.get("name", ""), wanted.get("arguments") or {}
        result = call(self.tools, name, arguments)
        self.messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
        return Step("tool", name, arguments if isinstance(arguments, dict) else {}, result)

    def _calls_written_as_text(self, answer: dict[str, Any]) -> list[dict[str, Any]]:
        """Small models often write the call as JSON in the text instead of making it."""
        text = answer.get("content", "").strip().removeprefix("```json").strip("`\n ")
        try:
            found = json.loads(text)
        except json.JSONDecodeError:
            return []
        if not isinstance(found, dict) or found.get("name") not in self.tools:
            return []
        arguments = found.get("arguments") or found.get("parameters") or {}
        return [{"function": {"name": found["name"], "arguments": arguments}}]
