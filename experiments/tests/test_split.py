"""The parts of the corpus the published figures were measured on."""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import CORPUS, SPLIT_RATIOS
from src.data.build import KEEP, clean, split
from src.utils import balanced_subsample, load_split


@pytest.fixture(scope="module")
def corpus() -> pd.DataFrame:
    return pd.read_parquet(CORPUS)


def test_splitting_again_gives_the_published_parts(corpus):
    again = split(corpus.drop(columns=["split", "split_order"]))
    pd.testing.assert_frame_equal(again, corpus)


def test_a_part_comes_in_its_published_order():
    test = load_split("test")
    assert len(test) == 5845
    assert test["split_order"].tolist() == list(range(5845))
    with pytest.raises(ValueError, match="no split"):
        load_split("holdout")


@pytest.mark.parametrize("name", SPLIT_RATIOS)
def test_every_part_has_the_same_mix(corpus, name):
    divided = corpus[corpus["split"].notna()]
    part = divided[divided["split"] == name]["label"]
    assert len(part) / len(divided) == pytest.approx(SPLIT_RATIOS[name], abs=0.005)
    everywhere = divided["label"].value_counts(normalize=True)
    here = part.value_counts(normalize=True)
    assert (here - everywhere).abs().max() < 0.02


def test_only_declared_commits_are_kept_and_the_type_is_taken_out():
    raw = pd.DataFrame(
        {
            "hash": ["a", "b", "c", "d"],
            "project": "shop",
            "diff_languages": "py",
            "message": ["fix(cart): handle empty", "no type", "perf: faster", "docs: "],
            "diff": ["diff --git a/a.py b/a.py\n+one\n-two\n+three"] * 4,
        }
    )
    [row] = clean(raw).to_dict("records")
    assert (row["hash"], row["label"], row["message"]) == ("a", "fix", "handle empty")
    assert (row["files_changed"], row["lines_added"], row["lines_removed"]) == (1, 2, 1)
    assert set(KEEP) - set(row) == {"split", "split_order"}


def test_upkeep_commits_are_one_type_and_belong_to_no_part(corpus):
    later = corpus[corpus["label"] == "chore"]
    assert later["split"].isna().all()
    raw = {"hash": "a", "project": "shop", "diff_languages": "py", "diff": "+x"}
    found = clean(pd.DataFrame([raw | {"message": m} for m in ("ci: a", "build(x): b", "chore: c")]))
    assert found["label"].tolist() == ["chore"] * 3


def test_balancing_never_repeats_rows():
    train = load_split("train")
    part = balanced_subsample(train, 1200, seed=42)
    available = train["label"].value_counts().clip(upper=1200)
    assert part["label"].value_counts().to_dict() == available.to_dict()
    assert not part["hash"].duplicated().any()
