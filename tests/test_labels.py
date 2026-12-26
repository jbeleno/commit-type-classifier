import pytest

from commit_type.labels import read_declared, without_types


@pytest.mark.parametrize(
    ("message", "declared", "text"),
    [
        ("feat: add login", "feat", "add login"),
        ("fix(auth): handle null", "fix", "handle null"),
        ("FIX: race condition", "fix", "race condition"),
        ("refactor!: rewrite the api", "refactor", "rewrite the api"),
        ("feat(api)!: drop v1", "feat", "drop v1"),
        ("chore: bump", "chore", "bump"),
        ("docs: README\n\nmore", "docs", "README\n\nmore"),
        ("note: not a type", None, "note: not a type"),
        ("fix the login", None, "fix the login"),
        ("", None, ""),
    ],
)
def test_the_declared_type_is_read(message, declared, text):
    found = read_declared(message)
    assert (found.type, found.text) == (declared, text)


def test_types_repeated_in_the_body_are_removed():
    squashed = "tx pool args (#12)\n\n* feat: tx pool args\n\n* fix(lint): single quotes"
    assert without_types(squashed) == "tx pool args (#12)\n\ntx pool args\n\nsingle quotes"
