from __future__ import annotations

import numpy as np

from src.llm.voting_ensemble import compare, vote
from src.models.ensemble import _search


def test_the_heaviest_answer_wins_and_the_first_breaks_a_tie():
    assert vote([["fix"], ["feat"], ["feat"]], [1, 0.4, 0.4]) == ["fix"]
    assert vote([["fix"], ["feat"], ["feat"]], [1, 0.6, 0.6]) == ["feat"]
    assert vote([["fix"], ["feat"]], [1, 1]) == ["fix"]


def test_a_voter_with_more_weight_than_the_rest_always_decides():
    table = compare().set_index("who decides")
    alone = table.loc["TF-IDF alone", "accuracy"]
    assert table.loc["The same with TF-IDF counted twice", "accuracy"] == alone
    assert table.loc["The same with TF-IDF counted twice", "differs from TF-IDF"] == 0


def test_the_search_moves_away_from_a_useless_model():
    y = np.array([0, 1] * 20)
    good, noise = np.eye(2)[y], np.eye(2)[1 - y]
    weights = _search(np.stack([good, noise]), y, draws=50)
    assert weights[0] > weights[1]
