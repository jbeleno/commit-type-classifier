from commit_type.labels import LABELS
from commit_type.training import elsewhere, elsewhere_report


def test_a_repository_is_measured_with_its_own_history(repository, model, monkeypatch):
    bump = "module shop\n\ngo 1.25\n"
    for message, name in (
        ("ci: use a newer Go", "ci.yml"),
        ("build(deps): bump", "go.mod"),
        ("perf: cache it", "go.sum"),
        ("fix: bump", "go.work.lock"),
        ("docs: explain", "guide.md"),
        ("fix: handle the empty cart", "cart.zig"),
        ("feat: handle the empty cart", "cart.nim"),
        ("explain", "README.md"),
    ):
        repository.commit(message, name, bump)
    repository.path.rename(repository.path.parent / "ada__shop")
    sha = "a" * 40
    monkeypatch.setattr(elsewhere, "DESIGN", {"ada/shop": sha})
    monkeypatch.setattr(elsewhere, "FRESH", {"ada/shop": sha})

    found = elsewhere.measure(repository.path.parent, model)

    assert found["fresh"] == found["design"]
    [one] = found["fresh"]
    assert (one.repository, one.sha) == ("ada/shop", sha)
    assert one.total == elsewhere.Counts(
        typed=7,
        known=6,
        right=4,
        most_common=2,
        fix=2,
        in_first_two=6,
        acted=4,
        acted_right=2,
    )
    assert {name: part.typed for name, part in one.parts.items()} == {
        "chore": 4,
        "docs": 1,
        "model": 2,
    }
    text = elsewhere_report.render(found)
    assert "agrees with the author **67%**" in text
    assert "| 7 | 67% | 33% | 57% | 50% |" in text
    assert "the model | 2 | 50% | 50% | 0% | – |" in text

    shares = elsewhere.usual_types(repository.path.parent)
    assert shares["docs"]["docs"] == 1
    assert shares["chore"] == dict.fromkeys(LABELS, 0) | {"chore": 2 / 3, "fix": 1 / 3}


def test_the_limit_of_the_corpus_is_counted_without_acting_on_it(repository, model, monkeypatch):
    for message, name in (
        ("test: add tests for the cart", "tests/test_cart.py"),
        ("fix: add tests for the shop", "tests/test_shop.py"),
        # Out: a language it never read, half a commit, and a rule.
        ("test: add tests for the cart", "tests/test_cart.rs"),
        ("test:", "tests/test_page.py"),
        ("ci: add tests for the cart", "go.sum"),
    ):
        repository.commit(message, name, "assert cart\n")
    repository.path.rename(repository.path.parent / "ada__shop")
    monkeypatch.setattr(elsewhere, "DESIGN", {"ada/shop": "a" * 40})
    monkeypatch.setattr(elsewhere, "FRESH", {"ada/shop": "a" * 40})

    found = elsewhere.measure(repository.path.parent, model)

    [one] = found["fresh"]
    assert (one.over_limit, one.over_limit_right) == (2, 1)
    assert (one.total.acted, one.parts["model"].acted) == (1, 0)
    assert "right in 50% of those 2. So with code the hook only suggests." in (
        elsewhere_report.render(found)
    )
