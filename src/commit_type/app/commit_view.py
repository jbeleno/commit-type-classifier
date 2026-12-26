"""First tab: paste a commit and read its type, with the reasons."""

from __future__ import annotations

import streamlit as st

from commit_type.app.examples import EXAMPLES
from commit_type.app.parts import coloured, type_bars
from commit_type.labels import MEANING, read_declared
from commit_type.model import Suggestion, default_model
from commit_type.wording import describe


def show_commit() -> None:
    first = next(iter(EXAMPLES))
    if "message" not in st.session_state:
        _load(first)
    st.pills(
        "Try one of these, or write yours below",
        list(EXAMPLES),
        default=first,
        key="example",
        on_change=lambda: _load(st.session_state.example),
    )
    # Above what it depends on, so that a phone shows it without scrolling.
    answer = st.container(key="answer")
    left, right = st.columns([3, 2], gap="large")
    with left:
        message = st.text_input("Message", key="message")
        diff = st.text_area("Diff", key="diff", height=230, help="What git diff prints. Optional.")
    if not message.strip() and not diff.strip():
        answer.info("Write a message or paste a diff to see its type.")
        return
    text = read_declared(message).text
    suggestion = default_model().suggest(text, diff)
    with answer:
        _show_answer(suggestion, text)
    with right:
        _show_reasons(suggestion)


def _load(name: str | None) -> None:
    if name is not None:
        st.session_state.message = EXAMPLES[name].message
        st.session_state.diff = EXAMPLES[name].diff


def _show_answer(suggestion: Suggestion, text: str) -> None:
    means = MEANING[suggestion.label]
    label, meaning = st.columns([1, 4], vertical_alignment="center")
    label.markdown(f"## {coloured(suggestion.label)}")
    with meaning:
        st.markdown(
            f"{means[0].upper()}{means[1:]}. "
            + (
                "No code here: a rule settles it, and the hook writes it for you."
                if suggestion.sure
                else f"Only a suggestion, it could also be **{suggestion.runner_up}**: you decide."
            )
        )
        if text:
            st.code(f"{suggestion.label}: {text}", language=None, wrap_lines=True)


def _show_reasons(suggestion: Suggestion) -> None:
    st.altair_chart(type_bars(suggestion.probabilities, "How likely each type is"), width="stretch")
    if suggestion.evidence:
        reasons = "\n".join(f"- {describe(token)}" for token in suggestion.evidence)
        st.markdown(f"What weighed the most:\n{reasons}")
