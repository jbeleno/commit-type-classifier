"""With code the hook only suggests: whatever the way to commit, git saves what was typed."""

import subprocess

import pytest

from commit_type import hook

MESSAGE = "add tests for the cart\n\n  More tests.  "
CLEANUPS = ["default", "strip", "scissors", "whitespace", "verbatim"]


@pytest.fixture
def with_code(repository, model):
    """Something staged with code, of which the model is as certain as it gets."""
    repository.commit("chore: start", "start.txt")
    hook.install(repository.path)
    repository.stage("tests/test_cart.py", "assert cart\n")
    diff = repository.git("diff", "--cached").stdout
    assert model.suggest(MESSAGE, diff).probability > model.threshold
    return repository


@pytest.fixture
def editor(repository, monkeypatch):
    """Make git open an editor that is this shell script; ``$1`` is the message file."""

    def use(script: str) -> None:
        file = repository.path.parent / "editor.sh"
        file.write_text(f"#!/bin/sh\n{script}\n")
        file.chmod(0o755)
        monkeypatch.setenv("GIT_EDITOR", f"'{file}'")

    return use


def saved_without_the_hook(repository, *arguments: str) -> str:
    """The message git saves for the same commit when there is no hook; undoes the commit."""
    repository.git("-c", "core.hooksPath=/dev/null", "commit", *arguments)
    message = repository.git("log", "-1", "--format=%B").stdout
    repository.git("reset", "-q", "--soft", "HEAD~1")
    return message


@pytest.mark.parametrize("cleanup", CLEANUPS)
@pytest.mark.parametrize("way", ["-m", "-F", "-m and -v", "--fixup", "--squash", "editor"])
def test_the_message_is_saved_as_typed(with_code, editor, tmp_path, cleanup, way):
    (tmp_path / "typed").write_text(MESSAGE)
    editor(f'cat "{tmp_path}/typed" "$1" > "$1.new" && mv "$1.new" "$1"')
    arguments = {
        "-m": ["-m", MESSAGE],
        "-F": ["-F", str(tmp_path / "typed")],
        "-m and -v": ["-v", "-m", MESSAGE],
        "--fixup": ["--fixup", "HEAD"],
        "--squash": ["--squash", "HEAD", "-m", "more"],
        "editor": [],
    }[way]
    # On the command line, where a hook cannot see it.
    arguments = [f"--cleanup={cleanup}", *arguments]
    expected = saved_without_the_hook(with_code, *arguments)

    done = with_code.git("commit", *arguments)

    assert with_code.git("log", "-1", "--format=%B").stdout == expected
    prefixed = way in {"--fixup", "--squash"}
    assert ("commit-type: maybe test (" in done.stderr) == (not prefixed)


def test_the_suggestion_says_that_nothing_was_written(with_code):
    done = with_code.git("commit", "-m", "test the cart")
    [line] = [line for line in done.stderr.splitlines() if line.startswith("commit-type:")]
    assert "then " in line
    assert line.endswith("your message stays as you write it")


@pytest.mark.parametrize("arguments", [["--amend", "--no-edit"], ["--amend", "-m", "test it"]])
def test_amending_is_left_alone(with_code, arguments):
    done = with_code.git("commit", *arguments)
    assert with_code.message() == ("test it" if "-m" in arguments else "chore: start")
    assert "commit-type" not in done.stderr


def test_merge_and_revert_are_left_alone(with_code):
    with_code.git("commit", "-q", "-m", "test the cart")
    with_code.git("switch", "-q", "-c", "side", "HEAD~1")
    with_code.commit("fix: total", "cart.py", "total = 0\n")
    joined = with_code.git("merge", "--no-ff", "-m", "join both", "main")
    assert with_code.message() == "join both"
    reverted = with_code.git("revert", "--no-edit", "main")
    assert with_code.message().startswith('Revert "test the cart"')
    assert "commit-type" not in joined.stderr + reverted.stderr


def test_code_next_to_upkeep_is_code(with_code):
    with_code.stage("go.sum", "module shop\n")
    with_code.git("commit", "-m", "test the cart")
    assert with_code.message() == "test the cart"


def test_only_documentation_is_a_suggestion_too(repository):
    repository.commit("chore: start", "start.txt")
    hook.install(repository.path)
    repository.stage("README.md", "# Shop\n")
    done = repository.git("commit", "-m", "explain the shop")
    assert repository.message() == "explain the shop"
    assert "commit-type: maybe docs (" in done.stderr


@pytest.mark.parametrize("arguments", [[], ["--no-edit"], ["--verbose"]])
def test_without_a_message_git_still_cancels(with_code, editor, arguments):
    editor("exit 0")
    with pytest.raises(subprocess.CalledProcessError):
        with_code.git("commit", *arguments)
    assert with_code.message() == "chore: start"


def test_another_comment_character_is_respected(with_code, editor):
    with_code.git("config", "core.commentChar", ";")
    with_code.git("rm", "-rq", "--cached", "tests")
    with_code.stage("go.sum", "module shop\n")
    editor('sed -i.old "1s/.*/; mine/" "$1"; echo "# kept" >> "$1"')
    with_code.git("commit")
    assert with_code.message() == "# kept"
