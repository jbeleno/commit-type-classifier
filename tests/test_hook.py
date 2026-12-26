"""The hook, installed in real repositories and called by the real ``git commit``."""

import subprocess
import time

import pytest

from commit_type import hook

README = "# Shop\n\nInstall it with make and open the page.\n"
MODULE = "module shop\n\ngo 1.25\n"


@pytest.fixture
def hooked(repository):
    repository.commit("chore: start", "start.txt")
    hook.install(repository.path)
    return repository


def test_a_type_settled_by_a_rule_is_written(hooked):
    hooked.stage("go.mod", MODULE)
    done = hooked.git("commit", "-m", "require a newer Go")

    assert hooked.message() == "chore: require a newer Go"
    assert "wrote chore" in done.stderr


@pytest.mark.parametrize("message", ["feat: explain", "chore(docs): explain", "fix!: explain"])
def test_the_author_always_wins(hooked, message):
    hooked.stage("README.md", README)
    hooked.git("commit", "-m", message)
    assert hooked.message() == message


def test_code_of_the_repository_is_never_run(hooked):
    hooked.stage("json.py", "raise SystemExit('the hook ran the code being committed')\n")
    hooked.stage("numpy/__init__.py", "raise SystemExit('and this one')\n")
    hooked.git("rm", "-q", "--cached", "json.py", "numpy/__init__.py")
    hooked.stage("go.mod", MODULE)
    done = hooked.git("commit", "-m", "require a newer Go")

    assert hooked.message() == "chore: require a newer Go"
    assert "the hook ran" not in done.stderr


def test_a_fixup_still_joins_its_commit(hooked, monkeypatch):
    hooked.commit("chore: module", "go.mod", "module shop\n")
    hooked.stage("go.mod", MODULE)
    hooked.git("commit", "--fixup", "HEAD")
    assert hooked.message() == "fixup! chore: module"

    monkeypatch.setenv("GIT_SEQUENCE_EDITOR", "true")
    hooked.git("rebase", "-q", "-i", "--autosquash", "HEAD~2")
    assert hooked.git("log", "--format=%s").stdout.splitlines() == ["chore: module", "chore: start"]


@pytest.mark.parametrize(
    "message",
    [
        "deps: newer Go",
        "deps(go)!: newer Go",
        "build/go: newer Go",
        "🔧 chore: newer Go",
        ":wrench: newer Go",
        "chore : newer Go",
        'Revert "newer Go"',
        "squash! newer Go",
        "amend! newer Go",
    ],
)
def test_any_other_prefix_is_respected(hooked, message):
    hooked.stage("go.mod", MODULE)
    hooked.git("commit", "-m", message)
    assert hooked.message() == message


def test_a_long_rule_of_dashes_is_read_at_once(repository, model):
    file = repository.path / "message"
    file.write_text("-" * 200_000 + "\nhandle the empty cart\n")
    started = time.monotonic()
    hook.prepare(repository.path, file, "message", model)
    assert time.monotonic() - started < 5


def test_amend_merge_and_rebase_keep_their_messages(hooked):
    hooked.git("switch", "-q", "-c", "side")
    hooked.stage("go.mod", MODULE)
    hooked.git("commit", "--no-verify", "-m", "feat: explain")
    hooked.git("commit", "-q", "--amend", "--no-edit")
    hooked.git("switch", "-q", "main")
    hooked.stage("go.sum", MODULE)
    hooked.git("-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "explain other things")
    hooked.git("switch", "-q", "side")
    hooked.git("cherry-pick", "main")
    assert hooked.message() == "explain other things"
    hooked.git("rebase", "-q", "main")
    hooked.git("merge", "-q", "--no-ff", "-m", "join both", "main")
    subjects = hooked.git("log", "--format=%s").stdout.splitlines()
    assert sum(subject.startswith("chore:") for subject in subjects) == 1


def test_amending_with_a_new_message_does_not_judge_only_what_is_added(hooked):
    hooked.commit("feat: handle the empty cart", "cart.py", "cart = []\n")
    hooked.stage("go.sum", MODULE)
    done = hooked.git("commit", "--amend", "-m", "handle the empty cart")
    assert hooked.message() == "handle the empty cart"
    assert "commit-type" not in done.stderr


def test_a_merge_finished_by_hand_keeps_its_message(hooked):
    hooked.git("switch", "-q", "-c", "side")
    hooked.commit("chore: module", "go.mod", MODULE)
    hooked.git("switch", "-q", "main")
    hooked.commit("docs: explain", "README.md", README)
    hooked.git("merge", "-q", "--no-ff", "--no-commit", "side")
    hooked.git("commit", "-m", "join both")
    assert hooked.message() == "join both"


def test_an_empty_message_still_cancels(hooked):
    hooked.stage("go.mod", MODULE)
    with pytest.raises(subprocess.CalledProcessError):
        hooked.git("commit", "-m", "")
    assert hooked.message() == "chore: start"


def test_a_broken_hook_never_blocks_a_commit(hooked):
    installed = hook.path_in(hooked.path)
    installed.write_text(installed.read_text().replace("-m commit_type", "-m no_such_module"))
    hooked.stage("README.md", README)
    hooked.git("commit", "-m", "explain")
    assert hooked.message() == "explain"


def test_partial_commits_use_their_own_changes(hooked):
    hooked.commit("chore: module", "go.mod", "module shop\n")
    hooked.stage("cart.go", "package shop\n")
    (hooked.path / "go.mod").write_text(MODULE)
    hooked.git("commit", "go.mod", "-m", "require a newer Go")
    assert hooked.message() == "chore: require a newer Go"


def test_the_hook_of_someone_else_is_never_touched(repository):
    theirs = hook.path_in(repository.path)
    theirs.parent.mkdir(exist_ok=True)
    theirs.write_text("#!/bin/sh\necho mine\n")

    with pytest.raises(hook.HookError, match="already exists"):
        hook.install(repository.path)
    with pytest.raises(hook.HookError, match="not installed by commit-type"):
        hook.remove(repository.path)
    assert theirs.read_text() == "#!/bin/sh\necho mine\n"


def test_install_twice_and_remove(repository):
    first = hook.install(repository.path)
    assert hook.install(repository.path) == first
    assert hook.remove(repository.path) == first
    assert not first.exists()
    with pytest.raises(hook.HookError, match="no hook"):
        hook.remove(repository.path)


def test_a_shared_hooks_folder_is_honoured(repository):
    repository.git("config", "core.hooksPath", ".githooks")
    hook.install(repository.path)
    assert (repository.path / ".githooks" / hook.NAME).exists()
