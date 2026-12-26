"""A small client for the Ollama server, which runs models on this computer."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    """Ollama is not running, or it could not answer."""


def _configured_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "") or DEFAULT_HOST
    return host if "://" in host else f"http://{host}"


@dataclass(frozen=True)
class Ollama:
    host: str = ""
    timeout: float = 120

    def models(self) -> list[str]:
        """Names of the models already downloaded that can hold a conversation."""
        found = self._ask("/api/tags", timeout=2)["models"]
        return sorted(model["name"] for model in found if "embed" not in model["name"])

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Return the message of the assistant, with its ``tool_calls`` if it made any."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 512},
        }
        if tools:
            body["tools"] = tools
        if as_json:
            body["format"] = "json"
        message: dict[str, Any] = self._ask("/api/chat", body)["message"]
        return message

    def _ask(self, path: str, body: Any = None, timeout: float | None = None) -> dict[str, Any]:
        request = urllib.request.Request(
            (self.host or _configured_host()).rstrip("/") + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                answer: dict[str, Any] = json.load(response)
                return answer
        except urllib.error.HTTPError as error:
            raise OllamaError(_reason(error)) from error
        except (OSError, json.JSONDecodeError) as error:
            raise OllamaError("Ollama is not answering. Start it with: ollama serve") from error


def _reason(error: urllib.error.HTTPError) -> str:
    try:
        return str(json.load(error)["error"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return f"Ollama answered with error {error.code}"
