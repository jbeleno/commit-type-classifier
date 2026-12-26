"""The language model is replaced by a local server that answers what each test says."""

import json

import pytest

from commit_type.llm.chat import MAX_STEPS, Conversation
from commit_type.llm.ollama import Ollama, OllamaError
from commit_type.llm.tools import toolbox
from commit_type.llm.write import MAX_DIFF, MAX_SUBJECT, draft_message

DOCS = "diff --git a/README.md b/README.md\n+Install it with make\n"


def draft(ollama, model, content: str, diff: str = DOCS) -> str:
    ollama.replies = [{"content": content}]
    return draft_message(diff, ollama.client, "small:1b", model).message


def test_the_words_come_from_the_llm_and_the_type_from_the_classifier(ollama, model):
    answer = json.dumps(
        {"scope": "readme", "subject": "explain how to\n install it.", "type": "fix"}
    )
    assert draft(ollama, model, answer) == "docs(readme): explain how to install it"


@pytest.mark.parametrize("content", ["", "no json", "[]", "{}", '{"subject": ""}', "null"])
def test_an_answer_that_is_not_a_subject_is_explained(ollama, model, content):
    with pytest.raises(OllamaError, match="try a larger one"):
        draft(ollama, model, content)


def test_long_diffs_are_cut_before_being_sent(ollama, model):
    draft(ollama, model, '{"subject": "x"}', DOCS + "+word\n" * 10_000)
    assert len(ollama.asked[0]["messages"][1]["content"]) < MAX_DIFF + 100


def test_a_subject_that_never_ends_is_cut(ollama, model):
    written = draft(ollama, model, json.dumps({"subject": "word " * 100}))
    assert len(written.partition(": ")[2]) == MAX_SUBJECT


@pytest.mark.usefixtures("no_ollama")
def test_without_ollama_the_message_says_how_to_start_it():
    with pytest.raises(OllamaError, match="ollama serve"):
        Ollama().models()


def test_errors_of_ollama_are_shown_as_they_are(ollama):
    ollama.replies = [{"error": "model 'x' not found"}]
    with pytest.raises(OllamaError, match="model 'x' not found"):
        ollama.client.chat("x", [])


@pytest.fixture
def conversation(ollama, model) -> Conversation:
    return Conversation(ollama.client, "small:1b", toolbox(model))


def wants(name: str, arguments: object) -> dict:
    return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_the_chat_runs_the_tool_and_shows_its_result(ollama, conversation, repository):
    repository.commit("docs: explain how to install", "README.md", "Install it\n")
    ollama.replies = [
        wants("audit_repository", {"path": str(repository.path), "last": "5"}),
        {"content": "You agree on all of them."},
    ]
    tool, answer = conversation.ask("how are my commits?")
    assert tool.result["agreement_with_declared_types"] == 1
    assert answer.text == "You agree on all of them."
    assert ollama.asked[1]["messages"][-1]["role"] == "tool"


def test_a_call_written_as_text_is_understood(ollama, conversation):
    call = {"name": "classify_commit", "parameters": {"message": "add login"}}
    ollama.replies = [{"content": f"```json\n{json.dumps(call)}\n```"}, {"content": "Done."}]
    tool, _ = conversation.ask("classify: add login")
    assert tool.result["type"] in {"feat", "fix"}


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("delete_everything", {}, "no tool called"),
        ("audit_repository", {}, "path"),
        ("audit_repository", {"path": "/no/such/folder"}, "No such file"),
        ("classify_commit", "{broken", "Expecting"),
        ("classify_commit", {"language": "python"}, "language"),
    ],
)
def test_mistakes_of_the_llm_are_answered_not_raised(ollama, conversation, name, arguments, error):
    ollama.replies = [wants(name, arguments), {"content": "Sorry."}]
    tool, _ = conversation.ask("?")
    assert error in tool.result["error"]


def test_a_chat_that_never_ends_is_stopped(ollama, conversation):
    ollama.replies = [wants("classify_commit", {"message": "x"})] * MAX_STEPS
    assert "too many steps" in conversation.ask("?")[-1].text


def test_the_second_question_remembers_the_first(ollama, conversation):
    ollama.replies = [{"content": "one"}, {"content": "two"}]
    conversation.ask("first")
    conversation.ask("second")
    said = [message["content"] for message in ollama.asked[1]["messages"][1:]]
    assert said == ["first", "one", "second"]


def test_a_question_that_failed_can_be_asked_again(ollama, conversation):
    ollama.replies = [{"error": "out of memory"}, {"content": "hello"}]
    with pytest.raises(OllamaError, match="out of memory"):
        conversation.ask("hi")
    conversation.ask("hi")
    assert [message["role"] for message in conversation.messages] == ["system", "user", "assistant"]
