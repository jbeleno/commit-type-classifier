import json

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from commit_type.labels import LABELS
from commit_type.model import Model
from commit_type.training import corpus as source
from commit_type.training import metrics
from commit_type.training.candidates import SERVED, Candidate, as_tokens, candidates, diff_only
from commit_type.training.evaluation import _acting
from commit_type.training.reproduce import export, reproduce
from commit_type.training.rules import by_rule
from commit_type.training.validation import OutOfFold, out_of_fold, tune


@pytest.fixture(scope="module")
def corpus():
    return source.load()


def test_the_corpus_has_no_repeated_commits(corpus):
    assert not corpus["hash"].duplicated().any()
    assert set(corpus["label"]) == set(LABELS)


def test_another_file_is_not_taken_for_the_corpus(tmp_path):
    (tmp_path / "commits.parquet").write_bytes(b"something else")
    with pytest.raises(ValueError, match="not the published corpus"):
        source.load(tmp_path / "commits.parquet")


def test_no_project_is_on_both_sides(corpus):
    part = corpus.head(3000)
    simple = next(candidate for candidate in candidates() if candidate.key == "rule")
    folds = out_of_fold(simple, part).fold
    assert part.groupby("project")["hash"].count().max() > 1
    for project in part["project"].unique():
        assert len(set(folds[part["project"] == project])) == 1


class Neighbour(BaseEstimator, ClassifierMixin):
    """Right for the projects it was trained with; for others, only if it is told to be fair."""

    def __init__(self, fair=False):
        self.fair = fair

    def fit(self, projects, types):
        self.classes_ = np.unique(types)
        self.known_ = dict(zip(projects, types, strict=True))
        return self

    def predict_proba(self, projects):
        size = len(self.classes_)
        lost = np.full(size, 1 / size) if self.fair else np.eye(size)[0]
        return np.array(
            [np.eye(size)[self.known_[p]] if p in self.known_ else lost for p in projects]
        )


def test_no_commit_is_judged_by_a_model_that_saw_its_project(corpus):
    neighbour = Candidate("n", "N", lambda part: part["project"].to_numpy(), Neighbour(fair=True))
    part = corpus.head(3000)
    found = out_of_fold(neighbour, part)
    assert found.probability.max() == pytest.approx(1 / part["label"].nunique())


def test_settings_are_chosen_on_projects_left_aside():
    projects = np.repeat(np.arange(60), 5)
    types = projects % 2
    neighbour = Candidate("neighbour", "Neighbour", as_tokens, Neighbour(), {"fair": [False, True]})
    assert tune(neighbour, projects, types, projects).fair


def test_the_limit_to_act_comes_from_other_projects():
    types = np.zeros(200, dtype=np.int64)
    fold = np.repeat([0, 1], 100)
    probability = np.zeros((200, len(LABELS)))
    # Just as sure in both halves, but always right in the first and wrong in the second.
    probability[fold == 0, 0] = probability[fold == 1, 1] = 0.9
    acting = _acting(OutOfFold(candidates()[0], probability, fold), types)
    assert (acting.share, acting.precision) == (0.5, 0)


def test_a_model_can_be_judged_on_less_than_it_learned_from(corpus):
    class Told(BaseEstimator, ClassifierMixin):
        """Right for certain while the message is there, and always `feat` without it."""

        def fit(self, found, types):
            assert all(any(t.startswith("word:") for t in tokens) for tokens in found[:50])
            self.classes_ = np.unique(types)
            return self

        def predict_proba(self, found):
            told = np.array([any(t.startswith("word:") for t in tokens) for tokens in found])
            return np.eye(len(self.classes_))[np.where(told, 1, 0)]

    part = corpus[corpus["message"].str.contains("[a-z]")].head(3000)
    told = Candidate("told", "Told", as_tokens, Told())
    assert set(out_of_fold(told, part).probability.argmax(axis=1)) == {1}
    assert set(out_of_fold(told, part, judged_on=diff_only).probability.argmax(axis=1)) == {0}


def test_serving_gives_the_same_answers_as_training(corpus):
    part = corpus.sample(2000, random_state=0)
    served = next(candidate for candidate in candidates() if candidate.key == SERVED)
    pipeline = served.estimator.fit(as_tokens(part), source.answers(part))
    model = export(pipeline, 0.5, {})

    some = corpus.iloc[5000:5100]
    expected = pipeline.predict_proba(as_tokens(some))
    found = [
        list(model.learned(message, diff).probabilities.values())
        for message, diff in zip(some["message"], some["diff"], strict=True)
    ]
    assert np.allclose(found, expected, atol=1e-9)


@pytest.mark.parametrize(
    ("tokens", "label"),
    [
        (["first:add", "docs:all"], "docs"),
        (["first:add", "tests:all"], "test"),
        (["first:add", "tests:none"], "feat"),
        (["first:rename"], "refactor"),
        (["first:handle"], "fix"),
        ([], "fix"),
    ],
)
def test_the_rule_anyone_would_try(tokens, label):
    assert by_rule(tokens) == label


def test_figures_match_a_hand_count():
    types = np.array([0, 0, 1, 1])
    said = np.array([0, 1, 1, 1])
    table = metrics.confusion(types, said)
    assert metrics.accuracy(table) == 0.75
    assert metrics.f1_by_type(table)[:2] == pytest.approx([2 / 3, 0.8])
    probability = np.array([[0.6, 0.4, 0, 0, 0, 0], [0.4, 0.5, 0.1, 0, 0, 0]])
    assert metrics.top_two(np.array([1, 2]), probability) == 0.5


def test_the_interval_is_wider_when_commits_come_in_groups():
    right = np.repeat([0.0, 1.0] * 10, 50)

    def share(weights):
        return np.array([right @ weights / weights.sum()])

    [grouped] = metrics.by_project(share, np.repeat(np.arange(20), 50))
    [alone] = metrics.by_project(share, np.arange(1000))
    assert grouped.value == alone.value == 0.5
    assert grouped.high - grouped.low > 3 * (alone.high - alone.low)


def test_the_limit_to_act_gives_the_precision_asked_for():
    sureness = np.array([0.9, 0.8, 0.7, 0.6])
    right = np.array([True, True, False, False])
    assert metrics.threshold_for(right, sureness, 1.0) == 0.8
    assert metrics.threshold_for(~right, sureness, 1.0) == 1.0


def test_reproduce_writes_the_model_and_the_report(tmp_path):
    reproduce(tmp_path, sample=1500)

    assert Model.load(tmp_path / "model.npz").suggest("add login", "").label
    report = (tmp_path / "docs" / "evaluation.md").read_text()
    assert "First published model" in report
    figures = json.loads((tmp_path / "metrics.json").read_text())
    upkeep = next(kind for kind in figures["types"] if kind["label"] == "chore")
    assert figures["first_five"]["commits"] == figures["commits"] - upkeep["commits"]
    assert {path.name for path in (tmp_path / "docs" / "img").iterdir()} == {
        "comparison.svg",
        "coverage.svg",
    }
