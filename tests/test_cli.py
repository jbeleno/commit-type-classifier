import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import pytest

from commit_type.cli import main

DOCS = "diff --git a/README.md b/README.md\n+Install it with make\n"


def test_suggest_reads_what_is_staged(repository, capsys):
    repository.stage("README.md", "Install it with make\n")
    assert main(["suggest", "--repository", str(repository.path)]) == 0
    assert capsys.readouterr().out.startswith("docs (")


def test_suggest_says_what_the_hook_would_do(repository, capsys):
    where = ["--repository", str(repository.path)]
    repository.stage("go.sum", "module shop\n")
    main(["suggest", "-m", "add tests for the cart", *where])
    repository.stage("tests/test_cart.py", "assert cart\n")
    main(["suggest", "-m", "add tests for the cart", *where])

    answers = [line for line in capsys.readouterr().out.splitlines() if "then" in line]
    assert [line.partition("  ")[2] for line in answers] == [
        "[the hook writes it]",
        "[only a suggestion]",
    ]


def test_suggest_reads_a_file_and_answers_in_json(tmp_path, capsys):
    (tmp_path / "change.diff").write_text(DOCS)
    arguments = ["suggest", "-m", "explain it", "--diff", str(tmp_path / "change.diff"), "--json"]
    assert main(arguments) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["type"] == "docs"
    assert set(answer) == {"type", "sure", "probabilities", "evidence"}


def test_a_message_is_enough_outside_a_repository(tmp_path, capsys):
    assert main(["suggest", "-m", "handle empty cart", "--repository", str(tmp_path)]) == 0
    assert capsys.readouterr().out.startswith("fix (")


def test_nothing_to_look_at_is_explained(repository, capsys):
    assert main(["suggest", "--repository", str(repository.path)]) == 2
    assert "nothing is staged" in capsys.readouterr().err


def test_a_blank_message_is_no_message(repository, capsys):
    assert main(["suggest", "-m", "  ", "--repository", str(repository.path)]) == 2
    assert "nothing is staged" in capsys.readouterr().err


def test_a_diff_that_is_not_text_is_still_read(repository):
    command = [sys.executable, "-m", "commit_type", "suggest", "--diff", "-"]
    diff = DOCS.encode() + b"+ca\xf1on\n"
    done = subprocess.run(command, cwd=repository.path, input=diff, capture_output=True, check=True)
    assert done.stdout.startswith(b"docs (")


def test_a_repository_without_commits_is_explained(repository, capsys):
    assert main(["audit", str(repository.path)]) == 2
    assert capsys.readouterr().err == "commit-type: this repository has no commits yet\n"


def test_audit_marks_the_disagreements(repository, capsys):
    repository.commit("docs: explain how to install", "README.md", "Install it\n")
    repository.commit("test: explain how to run", "README.md", "Run it\n")
    assert main(["audit", str(repository.path)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("! ")
    assert out.splitlines()[1].startswith("  ")
    assert "they agree 50% of the time" in out


def test_audit_as_json(repository, capsys):
    repository.commit("docs: explain how to install", "README.md", "Install it\n")
    main(["audit", str(repository.path), "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert answer["agreement"] == 1
    assert answer["commits"][0]["declared"] == "docs"


def test_a_folder_that_is_not_a_repository(tmp_path, capsys):
    assert main(["audit", str(tmp_path)]) == 2
    assert "not a git repository" in capsys.readouterr().err


def test_the_hook_can_be_installed_and_removed(repository, capsys):
    where = ["--repository", str(repository.path)]
    assert main(["hook", "install", *where]) == 0
    assert main(["hook", "remove", *where]) == 0
    assert main(["hook", "remove", *where]) == 2
    assert "no hook to remove" in capsys.readouterr().err


def test_reading_only_the_first_lines_is_not_an_error(repository):
    for number in range(30):
        repository.commit(f"docs: page {number}")
    command = f"'{sys.executable}' -m commit_type audit '{repository.path}' | head -1"
    done = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
    assert len(done.stdout.splitlines()) == 1
    assert done.stderr == ""


def test_using_the_model_does_not_load_the_training_libraries():
    code = (
        "import sys; from commit_type.cli import main; main(['suggest', '-m', 'add login', "
        "'--diff', '/dev/null']); print([m for m in ('sklearn', 'pandas') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert done.stdout.splitlines()[-1] == "[]"


@pytest.mark.parametrize("number", ["0", "-3", "many"])
def test_impossible_limits_are_rejected(number, capsys):
    with pytest.raises(SystemExit):
        main(["audit", "--last", number])
    assert "--last" in capsys.readouterr().err


@pytest.mark.parametrize("port", ["0", "70000", "http"])
def test_a_port_that_does_not_exist_is_rejected(port, capsys):
    with pytest.raises(SystemExit):
        main(["demo", "--port", port])
    assert "--port" in capsys.readouterr().err


def test_a_taken_port_is_explained(capsys):
    with socket.create_server(("127.0.0.1", 0)) as other:
        port = other.getsockname()[1]
        assert main(["demo", "--port", str(port)]) == 2
    assert f"port {port} is taken" in capsys.readouterr().err


def test_a_trial_never_replaces_the_served_model(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "commit_type.training.reproduce.reproduce", lambda *given: calls.append(given)
    )
    main(["reproduce", "--sample", "500"])
    main(["reproduce", "--sample", "500", "--output", "elsewhere"])
    main(["reproduce"])
    assert calls == [(Path("trial"), 500), (Path("elsewhere"), 500), (None, None)]


def test_write_uses_the_first_model_there_is(ollama, repository, capsys):
    repository.stage("README.md", "Install it with make\n")
    ollama.names = ["nomic-embed-text", "small:1b"]
    ollama.replies = [{"content": '{"subject": "explain it"}'}]
    assert main(["write", "--repository", str(repository.path)]) == 0
    assert capsys.readouterr().out == "docs: explain it\n"
    assert ollama.asked[0]["model"] == "small:1b"


def test_write_without_models_says_how_to_get_one(ollama, repository, capsys):
    ollama.names = []
    assert main(["write", "--repository", str(repository.path)]) == 2
    assert "ollama pull" in capsys.readouterr().err


def answers(port: int, within: float) -> bool:
    limit = time.monotonic() + within
    while time.monotonic() < limit:
        try:
            with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def test_the_demo_opens_without_questions_and_frees_its_port(tmp_path):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    command = [sys.executable, "-m", "commit_type", "demo", "--port", str(port)]
    for opener in ("open", "xdg-open"):
        (tmp_path / opener).write_text("#!/bin/sh\n")
        (tmp_path / opener).chmod(0o755)
    # Someone who never used Streamlit, and no browser popping up during the tests.
    environment = os.environ | {"HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    with (tmp_path / "said").open("w+") as said:
        server = subprocess.Popen(
            command, env=environment, stdin=subprocess.DEVNULL, stdout=said, cwd=tmp_path
        )
        try:
            assert answers(port, within=30)
        finally:
            server.terminate()
            server.wait(timeout=10)
        said.seek(0)
        text = said.read()
    assert f"http://localhost:{port}" in text
    assert "Email" not in text
    assert not answers(port, within=0.5)
