import subprocess
from pathlib import Path

import pytest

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
