"""Amending with ``-m``: git does not tell the hook, and only a part of the commit is staged."""

import os

import pytest

from commit_type import amending, hook

MESSAGE = "handle the empty cart"
# The command of the hook, on a system without /proc.
WITHOUT_PROC = (
    "import pathlib, sys; from commit_type import amending, cli; "
    "amending._PROC = pathlib.Path('/no/proc'); sys.exit(cli.main())"
)


@pytest.fixture
def lockfile_staged(repository):
    """A lockfile staged on top of a commit with code."""
    repository.commit("feat: handle the empty cart", "cart.py", "cart = []\n")
    hook.install(repository.path)
    repository.stage("go.sum", "example.org/cart v1.0.0\n")
    return repository


@pytest.fixture
def useless_ps(tmp_path, monkeypatch):
    """A ``ps`` that rejects the options, like the one of BusyBox."""
    ps = tmp_path / "bin" / "ps"
    ps.parent.mkdir()
    ps.write_text("#!/bin/sh\nexit 1\n")
    ps.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ps.parent}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize(
    "command",
    [
        ["commit", "--amend"],
        ["commit", "--am"],
        ["-C", "../a repository", "commit", "--amend"],
        ["-c", "alias.again=commit --amend", "again"],
        ["-c", "alias.again=!git commit --amend", "again"],
    ],
    ids=" ".join,
)
def test_every_way_to_amend_is_left_alone(lockfile_staged, command):
    done = lockfile_staged.git(*command, "-m", MESSAGE)
    assert lockfile_staged.message() == MESSAGE
    assert "commit-type" not in done.stderr


def test_a_message_about_amending_is_not_an_amend(lockfile_staged):
    done = lockfile_staged.git("commit", "-m", "explain --amend")
    assert lockfile_staged.message().endswith("explain --amend")
    assert "chore" in done.stderr


@pytest.mark.usefixtures("useless_ps")
@pytest.mark.parametrize("options", [[], ["--amend"]], ids=["commit", "amend"])
def test_without_ps_or_proc_it_never_writes(lockfile_staged, options):
    installed = hook.path_in(lockfile_staged.path)
    script = installed.read_text().replace("-m commit_type", f'-c "{WITHOUT_PROC}"')
    installed.write_text(script)

    done = lockfile_staged.git("commit", *options, "-m", MESSAGE)
    assert lockfile_staged.message() == MESSAGE
    assert "maybe chore" in done.stderr


@pytest.mark.usefixtures("useless_ps")
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["git", "commit", "-m", "explain --amend"], False),
        (["/usr/bin/git", "-C", "a folder", "commit", "--amend"], True),
        (["/usr/lib/git-core/git-commit", "--amend"], True),
        (["git", "citool", "--amend"], None),
    ],
)
def test_without_ps_it_reads_proc(tmp_path, monkeypatch, command, expected):
    monkeypatch.setattr(amending, "_PROC", tmp_path)
    shell, git = os.getppid(), 1_000_000_000
    for pid, parent, words in [(shell, git, ["/bin/sh", "a hook"]), (git, 0, command)]:
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_text("\0".join([*words, ""]))
        (tmp_path / str(pid) / "status").write_text(f"Name:\tx\nPPid:\t{parent}\n")
    assert amending.amending() is expected


@pytest.mark.parametrize("broken", [False, True], ids=["working", "broken"])
def test_the_line_for_the_hook_of_someone_else_lets_it_go_on(repository, broken):
    repository.commit("chore: start", "start.txt")
    theirs = hook.path_in(repository.path)
    theirs.parent.mkdir(exist_ok=True)
    theirs.write_text("#!/bin/sh\n")
    with pytest.raises(hook.HookError) as refused:
        hook.install(repository.path)
    line = str(refused.value).splitlines()[-1]
    if broken:
        line = line.replace("-m commit_type", "-m no_such_module")
    theirs.write_text(f"#!/bin/sh\nset -e\n{line}\necho the rest of mine\n")
    theirs.chmod(0o755)

    repository.stage("go.sum", "example.org/cart v1.0.0\n")
    done = repository.git("commit", "-m", "bump it")
    assert "the rest of mine" in done.stderr
    assert repository.message() == ("bump it" if broken else "chore: bump it")

    done = repository.git("commit", "--amend", "-m", "bump it again")
    assert "the rest of mine" in done.stderr
    assert repository.message() == "bump it again"
