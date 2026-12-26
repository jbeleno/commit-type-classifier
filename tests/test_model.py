import numpy as np
import pytest

from commit_type.labels import LABELS
from commit_type.model import Model
from commit_type.wording import describe

ORIGINAL = "diff --git a/README.md b/README.md\n+Install it with make\n"


@pytest.fixture
def tiny() -> Model:
    return Model(
        vocabulary=("first:add", "word:add"),
        idf=np.array([1.0, 1.0]),
        weights=np.array([[2.0, 1.0], [0, 0], [0, 0], [0, 0], [-1.0, 0.0], [0, 0]]),
        intercept=np.zeros(6),
        threshold=0.5,
        origin={"commits": 1},
    )


def test_probabilities_cover_every_type(model):
    found = model.suggest("add login", "")
    assert list(found.probabilities) == list(LABELS)
    assert sum(found.probabilities.values()) == pytest.approx(1)
    assert found.probability == max(found.probabilities.values())


def test_a_commit_without_any_known_token_is_not_sure(model):
    found = model.suggest("", "")
    assert not found.sure
    assert found.evidence == ()


@pytest.mark.parametrize(
    ("message", "diff", "label"),
    [
        ("explain how to install", ORIGINAL, "docs"),
        (
            "cover the empty cart",
            "diff --git a/tests/test_cart.py b/tests/test_cart.py\n+x",
            "test",
        ),
        ("handle an empty cart", "diff --git a/cart.py b/cart.py\n-a\n+if not cart:", "fix"),
    ],
)
def test_easy_commits(model, message, diff, label):
    assert model.suggest(message, diff).label == label


def test_files_without_code_settle_the_type(model):
    found = model.suggest("handle the login", "diff --git a/go.sum b/go.sum\n+x\n")
    assert (found.label, found.sure, found.evidence) == ("chore", True, ("upkeep:all",))
    assert found.probability < 1


def test_it_never_acts_on_a_language_it_did_not_read(model):
    diff = "diff --git a/tests/test_cart.{0} b/tests/test_cart.{0}\n+assert cart\n"
    known, unknown = (model.suggest("test the cart", diff.format(x)) for x in ("py", "rs"))
    assert known.sure
    assert unknown.label == "test"
    assert not unknown.sure


def test_it_never_acts_on_half_a_commit(model):
    diff = "diff --git a/tests/test_cart.py b/tests/test_cart.py\n+assert cart\n"
    assert model.suggest("test the cart", diff).sure
    assert model.learned("", diff).sure
    assert not model.suggest("", diff).sure
    assert not model.suggest("test the cart", "").sure


def test_the_evidence_is_what_favours_the_answer(tiny):
    found = tiny.suggest("add", "")
    assert found.label == "feat"
    assert found.evidence == ("first:add", "word:add")


def test_every_token_of_the_model_can_be_said_in_words(model):
    phrases = [describe(token) for token in model.vocabulary]
    assert all(phrases)
    assert not any(phrase.startswith(("language:", "files:", "tests:")) for phrase in phrases)


def test_a_model_survives_being_saved(tiny, tmp_path):
    tiny.save(tmp_path / "model.npz")
    again = Model.load(tmp_path / "model.npz")
    assert again.vocabulary == tiny.vocabulary
    assert again.threshold == tiny.threshold
    assert again.suggest("add", "").probabilities == pytest.approx(
        tiny.suggest("add", "").probabilities
    )


def test_opening_a_model_never_runs_code(tmp_path):
    class Trap:
        def __reduce__(self):
            return (pytest.fail, ("the file ran code",))

    trapped = np.empty(1, dtype=object)
    trapped[0] = Trap()
    with (tmp_path / "model.npz").open("wb") as file:
        np.savez(file, meta=trapped)
    with pytest.raises(ValueError, match="allow_pickle"):
        Model.load(tmp_path / "model.npz")


def test_weights_must_match_the_vocabulary(tiny):
    with pytest.raises(ValueError, match="tokens"):
        Model(("one",), tiny.idf, tiny.weights, tiny.intercept, 0.5)
