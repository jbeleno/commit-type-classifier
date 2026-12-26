import pytest

from commit_type.diff import Diff
from commit_type.git import GitError, history, staged_diff


def test_history_is_read_newest_first(repository):
    repository.commit("feat: one")
    repository.commit("fix: two\n\nwith a body")

    newest, oldest = history(repository.path, 10)

    assert newest.subject == "fix: two"
    assert newest.message == "fix: two\n\nwith a body"
    assert oldest.subject == "feat: one"
    assert Diff(newest.diff).paths == ["file.py"]
    assert Diff(newest.diff).added == ["# fix: two", "", "with a body"]


def test_the_limit_and_merges(repository):
    repository.commit("feat: base")
    repository.git("switch", "-q", "-c", "side")
    repository.commit("fix: side", "side.py")
    repository.git("switch", "-q", "main")
    repository.commit("fix: main", "main.py")
    repository.git("merge", "-q", "--no-ff", "-m", "merge side", "side")

    assert "merge side" not in [commit.subject for commit in history(repository.path, 10)]
    assert len(history(repository.path, 2)) == 2


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("diff.mnemonicPrefix", "true"),
        ("diff.noprefix", "true"),
        ("color.ui", "always"),
        ("diff.external", "false"),
        ("log.showSignature", "true"),
        ("diff.context", "0"),
    ],
)
def test_personal_settings_do_not_change_what_the_model_reads(repository, setting, value):
    repository.commit("feat: base", content="a\nb\nc\n")
    repository.commit("fix: change", content="a\nB\nc\n")
    before = history(repository.path, 1)[0].diff
    repository.stage("file.py", "staged\n")
    staged = staged_diff(repository.path)

    repository.git("config", setting, value)

    assert history(repository.path, 1)[0].diff == before
    assert staged_diff(repository.path) == staged


def test_file_names_with_accents_and_spaces(repository):
    repository.commit("docs: guide", "docs/guía rápida.md")
    assert Diff(history(repository.path, 1)[0].diff).paths == ["docs/guía rápida.md"]


def test_commits_with_binary_files_and_no_changes(repository):
    (repository.path / "image.png").write_bytes(bytes(range(256)))
    repository.git("add", "image.png")
    repository.git("commit", "-q", "-m", "feat: image")
    repository.git("commit", "-q", "--allow-empty", "-m", "fix: nothing")

    empty, binary = history(repository.path, 5)
    assert empty.diff == ""
    assert Diff(binary.diff).paths == ["image.png"]


def test_a_folder_without_repository_is_explained(tmp_path):
    for read in (staged_diff, lambda folder: history(folder, 5)):
        with pytest.raises(GitError, match="not a git repository"):
            read(tmp_path)


def test_a_repository_without_commits_is_explained(repository):
    with pytest.raises(GitError):
        history(repository.path, 5)
