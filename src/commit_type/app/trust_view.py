"""Third tab: how right the model is, and where it is not."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from commit_type.labels import OTHER_TYPES

PACKAGE = Path(__file__).parents[1]


@st.cache_data
def load_figures(name: str) -> dict[str, Any]:
    figures: dict[str, Any] = json.loads((PACKAGE / name).read_text(encoding="utf-8"))
    return figures


def show_trust() -> None:
    metrics = load_figures("metrics.json")
    models = {model["key"]: model for model in metrics["models"]}
    served, always_fix = models["tokens"], models["majority"]
    acting = metrics["acting"]
    _on_other_repositories(load_figures("elsewhere.json")["fresh"])
    st.subheader(
        "On commits like those it learned from, right "
        f"{served['accuracy']['value']:.0%} of the time"
    )
    st.markdown(
        f"Measured on {metrics['commits']:,} commits from {metrics['projects']:,} projects, "
        "always with a model that never saw the project. Saying “fix” every time would get "
        f"{always_fix['accuracy']['value']:.0%}, so read that figure with care.\n\n"
        f"- The right type is one of its first two **{served['top_two']:.0%}** of the time.\n"
        f"- From a probability of {acting['threshold']:.0%} ({acting['share']:.0%} of the "
        f"commits) it is right **{acting['precision']:.0%}** of the time.\n"
        "- It learned from messages in English and short diffs. With others it is less right.\n"
        f"- It never answers {', '.join(OTHER_TYPES[:-1])} or {OTHER_TYPES[-1]}."
    )
    rows = pd.DataFrame(metrics["types"]).rename(
        columns={"label": "Type", "precision": "Right when said", "recall": "Found"}
    )
    long = rows.melt("Type", ["Right when said", "Found"], "Figure", "Share")
    chart = (
        alt.Chart(long, title=alt.Title("Type by type", anchor="start"))
        .mark_bar(height=11)
        .encode(
            alt.X("Share:Q", title=None, axis=alt.Axis(format=".0%", grid=False)),
            alt.Y("Type:N", sort=None, title=None),
            alt.YOffset("Figure:N", sort=None),
            alt.Color(
                "Figure:N",
                sort=None,
                title=None,
                scale=alt.Scale(range=["#38bdf8", "#94a3b8"]),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=["Type:N", "Figure:N", alt.Tooltip("Share:Q", format=".0%")],
        )
        .properties(height=alt.Step(16))
    )
    st.altair_chart(chart, width="stretch")


def _on_other_repositories(found: list[dict[str, Any]]) -> None:
    totals = [one["total"] for one in found]
    code = [one["parts"]["model"] for one in found]

    st.subheader(
        "In a new repository, it agrees with the author "
        f"{_share(totals, 'right', 'known'):.0%} of the time"
    )
    st.markdown(
        f"The latest commits of {len(found)} public repositories that had no part in building "
        f"it. The hook writes the type in {_share(totals, 'acted', 'typed'):.0%} of the commits, "
        "those that only change lockfiles, CI or settings: a rule settles them, and it is right "
        f"in **{_share(totals, 'acted_right', 'acted'):.0%}**. **Where there is code** it agrees "
        f"{_share(code, 'right', 'known'):.0%} of the time, so it only suggests: even "
        "when it is most certain, it is right in just "
        f"{_share(found, 'over_limit_right', 'over_limit'):.0%}."
    )
    rows = pd.DataFrame(
        {
            "Agrees": [f"{one['right'] / one['known']:.0%}" for one in totals],
            "Agrees, with code": [f"{one['right'] / one['known']:.0%}" for one in code],
            "Right when it writes": [f"{one['acted_right'] / one['acted']:.0%}" for one in totals],
        },
        index=pd.Index([one["repository"].partition("/")[2] for one in found], name="Repository"),
    )
    st.table(rows)


def _share(counts: list[dict[str, Any]], part: str, whole: str) -> float:
    return sum(one[part] for one in counts) / sum(one[whole] for one in counts)
