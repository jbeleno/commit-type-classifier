"""Pieces shared by the views: the colour of each type and its bars."""

from __future__ import annotations

import altair as alt
import pandas as pd

from commit_type.labels import LABELS, MEANING

COLOURS: dict[str, str] = {
    "feat": "#22c55e",
    "fix": "#f87171",
    "docs": "#38bdf8",
    "refactor": "#a78bfa",
    "test": "#fbbf24",
    "chore": "#94a3b8",
}

# Streamlit's own names for the closest colours, for text inside Markdown.
_TEXT = {
    "feat": "green",
    "fix": "red",
    "docs": "blue",
    "refactor": "violet",
    "test": "orange",
    "chore": "gray",
}


def coloured(label: str) -> str:
    return f":{_TEXT[label]}[{label}]"


def type_bars(shares: dict[str, float], title: str) -> alt.LayerChart:
    """One bar per type, always in the same order so that two charts can be compared."""
    rows = pd.DataFrame(
        {
            "type": LABELS,
            "share": [shares[label] for label in LABELS],
            "meaning": [MEANING[label] for label in LABELS],
        }
    )
    base = alt.Chart(rows, title=alt.Title(title, anchor="start", fontSize=13, fontWeight="normal"))
    y = alt.Y("type:N", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False))
    x = alt.X("share:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 1.12]))
    colour = alt.Color(
        "type:N", legend=None, scale=alt.Scale(domain=list(COLOURS), range=list(COLOURS.values()))
    )
    tooltip = [
        alt.Tooltip("type:N", title="Type"),
        alt.Tooltip("meaning:N", title="Means"),
        alt.Tooltip("share:Q", title="Share", format=".0%"),
    ]
    bars = base.mark_bar(height=14, cornerRadiusEnd=2).encode(x, y, colour, tooltip=tooltip)
    figures = base.mark_text(align="left", dx=6).encode(
        x, y, alt.Text("share:Q", format=".0%"), color=alt.value("#cbd5e1")
    )
    return alt.layer(bars, figures).properties(height=alt.Step(26))
