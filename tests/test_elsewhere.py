from commit_type.labels import LABELS
from commit_type.training import elsewhere


def test_a_repository_is_measured_with_its_own_history(repository, model, monkeypatch):
    bump = "module shop\n\ngo 1.25\n"
    for message, name in (
        ("ci: use a newer Go", "ci.yml"),
        ("build(deps): bump", "go.mod"),
        ("perf: cache it", "go.sum"),
        ("fix: bump", "go.work.lock"),
        ("docs: explain", "guide.md"),
        ("explain", "README.md"),
    ):
        repository.commit(message, name, bump)
    repository.path.rename(repository.path.parent / "ada__shop")
    sha = "a" * 40
    monkeypatch.setattr(elsewhere, "DESIGN", {"ada/shop": sha})
    monkeypatch.setattr(elsewhere, "FRESH", {"ada/shop": sha})

    found = elsewhere.measure(repository.path.parent, model)

    assert found["fresh"] == found["design"]
    assert found["fresh"][0] == elsewhere.Found(
        "ada/shop",
        sha,
        typed=5,
        known=4,
        right=3,
        most_common=2,
        in_first_two=4,
        acted=4,
        acted_right=2,
    )
    text = elsewhere.render(found)
    assert "agrees with the author **75%**" in text
    assert "| 5 | 75% | 50% | 80% | 50% |" in text

    shares = elsewhere.usual_types(repository.path.parent)
    assert shares["docs"]["docs"] == 1
    assert shares["chore"] == dict.fromkeys(LABELS, 0) | {"chore": 2 / 3, "fix": 1 / 3}
