from commit_type.audit import audit, describe_audit
from commit_type.git import Commit
from commit_type.labels import LABELS

DOCS = "diff --git a/README.md b/README.md\n+Install it with make\n"


def test_agreement_counts_only_types_the_model_knows(model):
    result = audit(
        [
            Commit("a", "docs: explain how to install", DOCS),
            Commit("b", "docs: explain how to run", DOCS),
            Commit("c", "test: explain how to deploy", DOCS),
            Commit("d", "perf: explain", DOCS),
            Commit("e", "explain", DOCS),
        ],
        model,
    )
    assert result.agreement == 2 / 3
    assert result.always_most_common == 2 / 3
    assert (result.without_type, result.unknown_type) == (1, 1)
    assert result.suggested["docs"] == 5


def test_build_and_ci_agree_with_chore(model):
    bump = "diff --git a/go.mod b/go.mod\n+a\n"
    result = audit([Commit("a", "ci: bump", bump), Commit("b", "build(deps): bump", bump)], model)
    assert result.agreement == 1
    assert [reviewed.declared for reviewed in result.commits] == ["ci", "build"]


def test_being_sure_over_a_type_it_never_answers_is_a_mistake(model):
    bump = "diff --git a/go.mod b/go.mod\n+a\n"
    result = audit([Commit("a", "chore: bump", bump), Commit("b", "perf: bump", bump)], model)
    assert (result.agreement, result.agreement_when_sure) == (1, 0.5)
    assert describe_audit(result).endswith(
        "Where the hook writes the type by itself (2), they agree 50%."
    )


def test_the_declared_type_is_hidden_from_the_model(model):
    with_type, without = audit(
        [Commit("a", "fix: handle it", ""), Commit("b", "handle it", "")], model
    ).commits
    assert with_type.suggestion == without.suggestion


def test_a_history_without_types_has_no_agreement(model):
    result = audit([Commit("a", "explain", DOCS)], model)
    assert result.agreement is None
    assert describe_audit(result) == (
        "1 commits: 1 without a type, 0 with one the model does not know."
    )


def test_an_empty_history(model):
    assert audit([], model).suggested == dict.fromkeys(LABELS, 0)
