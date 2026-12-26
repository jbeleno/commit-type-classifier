"""Second tab: how well the model does on the history of a repository of yours."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from commit_type.app.parts import type_bars
from commit_type.audit import Audit, audit, describe_audit
from commit_type.git import GitError, history
from commit_type.model import default_model


def show_repository() -> None:
    st.markdown(
        "Compare the model with the types you already write. Nothing leaves this computer, "
        "and the repository is only read."
    )
    with st.form("repository", border=False):
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        folder = left.text_input("Folder of a Git repository", value=str(Path.cwd()))
        last = right.number_input("Commits", 1, 500, 100, 50)
        asked = st.form_submit_button("Compare", type="primary")
    if asked:
        try:
            with st.spinner("Reading the history…"):
                st.session_state.audit = audit(
                    history(Path(folder).expanduser(), int(last)), default_model()
                )
        except (GitError, OSError) as error:
            st.session_state.pop("audit", None)
            st.error(f"That folder cannot be read: {error}")
    if "audit" in st.session_state:
        _show_result(st.session_state.audit)


def _show_result(result: Audit) -> None:
    if result.comparable:
        agreed = sum(reviewed.agrees for reviewed in result.comparable)
        st.subheader(f"You agree on {agreed:,} of {len(result.comparable):,} commits with a type")
    else:
        st.subheader("Your commits have no types to compare with")
    st.markdown(describe_audit(result).replace("\n", "  \n"))
    if not result.commits:
        return
    shares = {k: n / len(result.commits) for k, n in result.suggested.items()}
    st.altair_chart(type_bars(shares, "Types the model sees"), width="stretch")

    only = st.toggle("Only where you disagree", value=bool(result.comparable))
    rows = [r for r in result.commits if not only or (r.comparable and not r.agrees)]
    st.dataframe(
        pd.DataFrame(
            {
                "commit": [r.commit.sha[:8] for r in rows],
                "yours": [r.declared or "" for r in rows],
                "model": [r.suggestion.label for r in rows],
                "sure": [100 * r.suggestion.probability for r in rows],
                "subject": [r.commit.subject for r in rows],
            }
        ),
        hide_index=True,
        column_config={
            "commit": st.column_config.TextColumn("Commit", width="small"),
            "yours": st.column_config.TextColumn("Yours", width="small"),
            "model": st.column_config.TextColumn("Model", width="small"),
            "sure": st.column_config.ProgressColumn(
                "How likely", format="%.0f %%", min_value=0, max_value=100, width="small"
            ),
            "subject": st.column_config.TextColumn("Subject", width="large"),
        },
    )
