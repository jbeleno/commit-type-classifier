"""The hook, installed in real repositories and called by the real ``git commit``."""

import time
from dataclasses import replace

import pytest

from commit_type import hook

README = "# Shop\n\nInstall it with make and open the page.\n"
MODULE = "module shop\n\ngo 1.25\n"


@pytest.fixture
def hooked(repository):
    repository.commit("chore: start", "start.txt")
    hook.install(repository.path)
    return repository


def write_with_editor(repository, monkeypatch, script: str) -> None:
    """Make git open an ``editor`` that is this shell script; ``$1`` is the message file."""
    editor = repository.path.parent / "editor.sh"
    editor.write_text(f"#!/bin/sh\n{script}\n")
    editor.chmod(0o755)
    monkeypatch.setenv("GIT_EDITOR", f"'{editor}'")


def test_a_sure_type_is_written(hooked):
    hooked.stage("go.mod", MODULE)
    done = hooked.git("commit", "-m", "require a newer Go")

    assert hooked.message() == "chore: require a newer Go"
    assert "wrote chore" in done.stderr


def test_an_unsure_type_is_only_suggested(hooked, model):
    hooked.stage("x.js", "use(client)\n")
    (hooked.path / "MSG").write_text("use it")
    strict = replace(model, threshold=1.1)

    note = hook.prepare(hooked.path, hooked.path / "MSG", "message", strict)

    assert "not sure enough" in note
    assert (hooked.path / "MSG").read_text() == "use it"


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


@pytest.mark.parametrize("cleanup", ["scissors", "whitespace", "verbatim"])
def test_the_suggestion_never_ends_in_the_commit(hooked, monkeypatch, cleanup):
    hooked.git("config", "commit.cleanup", cleanup)
    write_with_editor(hooked, monkeypatch, 'sed -i.old "1s/.*/docs: mine/" "$1"')
    hooked.stage("README.md", README)
    done = hooked.git("commit")

    assert hooked.message().startswith("docs: mine")
    assert "commit-type" not in hooked.message()
    assert ("commit-type: docs (" in done.stderr) == (cleanup != "scissors")


def test_with_an_editor_the_suggestion_is_a_comment(hooked, monkeypatch):
    write_with_editor(
        hooked, monkeypatch, f'cp "$1" "{hooked.path.parent}/seen"; echo "docs: mine" > "$1"'
    )
    hooked.stage("README.md", README)
    hooked.git("commit")

    seen = (hooked.path.parent / "seen").read_text().splitlines()
    assert seen[0] == ""
    assert seen[1].startswith("# commit-type: docs (")
    assert hooked.message() == "docs: mine"


def test_closing_the_editor_without_writing_still_cancels(hooked, monkeypatch):
    write_with_editor(hooked, monkeypatch, "exit 0")
    hooked.stage("README.md", README)
    with pytest.raises(Exception, match="returned non-zero"):
        hooked.git("commit")
    assert hooked.message() == "chore: start"


def test_the_diff_of_a_verbose_commit_is_not_read_as_the_message(hooked, monkeypatch):
    write_with_editor(hooked, monkeypatch, f'cp "$1" "{hooked.path.parent}/seen"; exit 0')
    hooked.stage("README.md", README)
    with pytest.raises(Exception, match="returned non-zero"):
        hooked.git("commit", "--verbose")
    seen = (hooked.path.parent / "seen").read_text()
    assert seen.index("commit-type:") < seen.index(">8")


def test_another_comment_character_is_respected(hooked, monkeypatch):
    hooked.git("config", "core.commentChar", ";")
    write_with_editor(hooked, monkeypatch, 'sed -i.old "1s/.*/docs: mine/" "$1"')
    hooked.stage("README.md", README)
    hooked.git("commit")
    assert hooked.message() == "docs: mine"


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
