"""The figures people read must be the ones that were measured."""

import json
from pathlib import Path

import pytest

import commit_type
from commit_type.training.corpus import ROOT

PACKAGE = Path(commit_type.__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
CARD = (ROOT / "docs" / "model-card.md").read_text(encoding="utf-8")
FRESH = json.loads((PACKAGE / "elsewhere.json").read_text(encoding="utf-8"))["fresh"]
METRICS = json.loads((PACKAGE / "metrics.json").read_text(encoding="utf-8"))


def share(counts: list[dict[str, int]], part: str, whole: str) -> str:
    return f"{sum(one[part] for one in counts) / sum(one[whole] for one in counts):.0%}"


def test_the_readme_says_how_right_it_is_on_other_repositories():
    total = [one["total"] for one in FRESH]
    right, first_two, same = (
        share(total, part, "known") for part in ("right", "in_first_two", "most_common")
    )
    assert f"| **{right}**, and {first_two} in its first two | {same} |" in README


@pytest.mark.parametrize("page", [README, CARD])
def test_the_part_the_model_decides_is_told_apart(page):
    code = [one["parts"]["model"] for one in FRESH]
    acted, right = share(code, "acted", "typed"), share(code, "acted_right", "acted")
    assert f"sure of {acted}, and right in {right} of those" in page
    assert share(code, "right", "known") in page


def test_the_readme_says_how_right_it_is_on_the_corpus():
    models = {model["key"]: model["accuracy"] for model in METRICS["models"]}
    served, always_fix = models["tokens"], models["majority"]["value"]
    interval = f"[{100 * served['low']:.1f} to {100 * served['high']:.1f}]"
    row = f"| **{served['value']:.1%}** {interval} | {always_fix:.1%} |"
    assert f"| {METRICS['commits']:,} commits with code" in README
    assert row in README
