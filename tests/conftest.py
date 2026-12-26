import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from commit_type.llm.ollama import Ollama
from commit_type.model import Model, default_model


@pytest.fixture(scope="session")
def model() -> Model:
    """The model published in the repository."""
    return default_model()


class Repository:
    """A real Git repository in a temporary folder."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.git("init", "--quiet", "--initial-branch=main")

    def git(self, *arguments: str, **options) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *arguments],
            cwd=self.path,
            check=True,
            capture_output=True,
            text=True,
            **options,
        )

    def stage(self, name: str, content: str) -> None:
        file = self.path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
        self.git("add", "--", name)

    def commit(self, message: str, name: str = "file.py", content: str | None = None) -> None:
        self.stage(name, content if content is not None else f"# {message}\n")
        self.git("commit", "--quiet", "-m", message)

    def message(self) -> str:
        return self.git("log", "-1", "--format=%B").stdout.strip()


@pytest.fixture
def repository(tmp_path, monkeypatch) -> Repository:
    config = tmp_path / "gitconfig"
    config.write_text("[user]\n name = Ada\n email = ada@example.org\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    folder = tmp_path / "a repository"
    folder.mkdir()
    return Repository(folder)


class FakeOllama:
    """Answers like Ollama with whatever ``replies`` holds, and remembers what it was asked."""

    def __init__(self) -> None:
        self.names: list[str] = ["small:1b"]
        self.replies: list[dict] = []
        self.asked: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self._send(200, {"models": [{"name": name} for name in fake.names]})

            def do_POST(self) -> None:
                size = int(self.headers["Content-Length"])
                fake.asked.append(json.loads(self.rfile.read(size)))
                reply = fake.replies.pop(0)
                if "error" in reply:
                    self._send(404, reply)
                else:
                    self._send(200, {"message": {"role": "assistant", "content": "", **reply}})

            def _send(self, status: int, body: dict) -> None:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *_: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.host = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def client(self) -> Ollama:
        return Ollama(self.host)


@pytest.fixture
def ollama(monkeypatch):
    fake = FakeOllama()
    monkeypatch.setenv("OLLAMA_HOST", fake.host)
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


@pytest.fixture
def no_ollama(monkeypatch) -> None:
    # Port 9 discards everything: nothing answers there.
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9")
