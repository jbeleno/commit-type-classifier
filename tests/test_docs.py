"""The figures people read must be the ones that were measured."""

import json
import re
from pathlib import Path

import pytest

import commit_type
from commit_type import hook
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
    assert not any(one["acted"] for one in code)
    limit = sum(one["over_limit"] for one in FRESH) / sum(one["typed"] for one in code)
    assert re.search(rf"\b{limit:.0%} (where|of the commits with code)", page)
    assert f"right in {share(FRESH, 'over_limit_right', 'over_limit')} of" in page
    assert share(code, "right", "known") in page


@pytest.mark.parametrize("page", [README, CARD])
def test_what_the_hook_writes_is_what_was_measured(page):
    total = [one["total"] for one in FRESH]
    assert f"{share(total, 'acted', 'typed')} of the commits" in page
    assert f"right in {share(total, 'acted_right', 'acted')} of them" in page


def test_the_example_of_the_readme_is_what_the_hook_says(repository):
    """Commits the two changes of the README and compares every line of ``commit-type``."""
    checkout = (
        "    total = sum(item.price for item in cart.items)\n    return charge(customer, total)\n"
    )
    head = "def checkout(cart, customer):\n"
    guard = "    if cart is None or not cart.items:\n        return Receipt.empty(customer)\n"
    needs = (
        '[project]\nname = "shop"\nversion = "1.0"\ndependencies = [\n    "requests>=2.{}",\n]\n'
    )
    repository.stage("pyproject.toml", needs.format(31))
    repository.commit("chore: start", "shop/checkout.py", head + checkout)
    hook.install(repository.path)

    said = []
    for name, content in (
        ("shop/checkout.py", head + guard + checkout),
        ("pyproject.toml", needs.format(32)),
    ):
        message = re.findall(r'^\$ git commit -am "(.+)"$', README, re.M)[len(said)]
        repository.stage(name, content)
        said += repository.git("commit", "-m", message).stderr.splitlines()

    assert said == re.findall(r"^commit-type: .+$", README, re.M)
    assert repository.git("log", "-2", "--format=%s").stdout in README


def test_the_readme_says_how_right_it_is_on_the_corpus():
    models = {model["key"]: model["accuracy"] for model in METRICS["models"]}
    served, always_fix = models["tokens"], models["majority"]["value"]
    interval = f"[{100 * served['low']:.1f} to {100 * served['high']:.1f}]"
    row = f"| **{served['value']:.1%}** {interval} | {always_fix:.1%} |"
    assert f"| {METRICS['commits']:,} commits with code" in README
    assert row in README
