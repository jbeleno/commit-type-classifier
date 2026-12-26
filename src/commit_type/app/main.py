"""Demo: paste a commit, read its type, and check the model on a repository of yours."""

import streamlit as st

from commit_type.app.assistant_view import show_assistant
from commit_type.app.commit_view import show_commit
from commit_type.app.repository_view import show_repository
from commit_type.app.trust_view import show_trust

st.set_page_config(page_title="Commit type", page_icon=":material/commit:", layout="centered")

# Streamlit leaves a blank band on top that pushes the answer off a phone screen.
st.html("<style>.stMainBlockContainer { padding-top: 3.5rem; max-width: 60rem }</style>")

st.title("What kind of commit is this?")
st.markdown(
    "Reads the message and the diff and says **feat**, **fix**, **docs**, **refactor**, "
    "**test** or **chore**. It runs on your computer, and works as a Git hook too."
)

views = {
    "One commit": show_commit,
    "Your repository": show_repository,
    "How right is it?": show_trust,
    "With a local LLM": show_assistant,
}
for tab, show in zip(st.tabs(list(views)), views.values(), strict=True):
    with tab:
        show()
