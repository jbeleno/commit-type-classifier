"""Fourth tab: what a language model running on this computer adds."""

from __future__ import annotations

import streamlit as st

from commit_type.llm.chat import Conversation, Step
from commit_type.llm.ollama import Ollama, OllamaError
from commit_type.llm.tools import toolbox
from commit_type.llm.write import draft_message
from commit_type.model import default_model

_HOW_TO_START = """The rest of the page works without this. To write whole messages, or ask \
questions about a repository, install [Ollama](https://ollama.com) and run:"""


def show_assistant() -> None:
    ollama = Ollama()
    try:
        models = ollama.models()
    except OllamaError:
        models = None
    if not models:
        st.subheader("This part needs a language model on your computer")
        st.markdown(_HOW_TO_START)
        start = "" if models is not None else "ollama serve\n"
        st.code(f"{start}ollama pull qwen2.5-coder:3b", language="bash")
        st.button("I have it running, look again")
        return
    llm = st.selectbox("Model", models)
    task = st.segmented_control(
        "Task", ["Write a message", "Ask about commits"], default="Write a message"
    )
    if task == "Ask about commits":
        _show_chat(ollama, llm)
    else:
        _show_draft(ollama, llm)


def _show_draft(ollama: Ollama, llm: str) -> None:
    diff = st.text_area("Diff to describe", value=st.session_state.get("diff", ""), height=240)
    if not st.button("Write it", type="primary", disabled=not diff.strip()):
        return
    try:
        with st.spinner(f"{llm} is reading the diff…"):
            draft = draft_message(diff, ollama, llm, default_model())
    except OllamaError as error:
        st.error(str(error))
        return
    st.code(draft.message, language=None, wrap_lines=True)
    st.caption("The words are from the language model; the type, from the classifier.")


def _show_chat(ollama: Ollama, llm: str) -> None:
    conversation = st.session_state.get("conversation")
    if conversation is None or conversation.llm != llm:
        conversation = Conversation(ollama, llm, toolbox(default_model()))
        st.session_state.conversation, st.session_state.steps = conversation, []
    for step in st.session_state.steps:
        _show_step(step)
    question = st.chat_input("Compare the last 20 commits of ~/my-repo")
    if not question:
        return
    asked = Step("user", question)
    _show_step(asked)
    try:
        with st.spinner(f"{llm} is thinking…"):
            answers = conversation.ask(question)
    except OllamaError as error:
        st.error(str(error))
        return
    for step in answers:
        _show_step(step)
    st.session_state.steps += [asked, *answers]


def _show_step(step: Step) -> None:
    if step.role == "tool":
        with st.expander(f"Used {step.text}", icon=":material/build:"):
            st.json({"asked": step.arguments, "answer": step.result})
        return
    with st.chat_message(step.role):
        st.markdown(step.text)
