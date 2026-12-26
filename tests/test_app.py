import pytest
from streamlit.testing.v1 import AppTest

from commit_type.demo import PAGE, arguments


@pytest.fixture
def app(no_ollama) -> AppTest:  # noqa: ARG001
    page = AppTest.from_file(str(PAGE), default_timeout=30).run()
    assert not page.exception
    return page


def answer(page: AppTest) -> str:
    return next(m.value for m in page.markdown if m.value.startswith("## "))


def test_the_first_screen_already_has_an_answer(app):
    # Before the fields in the page, which is what a phone shows on top.
    _, first, fields = app.tabs[0].children.values()
    assert "[fix]" in first.markdown[0].value
    assert fields.text_input[0].value == "handle an empty cart on checkout"
    assert app.code[0].value == "fix: handle an empty cart on checkout"


def test_what_is_written_changes_the_answer(app):
    app.text_area(key="diff").set_value("diff --git a/README.md b/README.md\n+Install it\n")
    app.text_input(key="message").set_value("docs: explain how to install").run()
    assert "[docs]" in answer(app)
    assert app.code[0].value == "docs: explain how to install"


def test_it_says_when_the_hook_writes_and_when_it_only_suggests(app):
    assert "Only a suggestion" in app.markdown[2].value
    app.button_group[0].set_value("Upkeep").run()
    assert app.markdown[2].value.startswith("Dependencies, builds and CI. No code here")
    assert "the hook writes it for you" in app.markdown[2].value


def test_an_empty_commit_asks_for_one(app):
    app.text_area(key="diff").set_value("")
    app.text_input(key="message").set_value("").run()
    assert "Write a message" in app.info[0].value


def test_a_repository_is_compared(app, repository):
    repository.commit("docs: explain how to install", "README.md", "Install it\n")
    repository.commit("explain how to run", "README.md", "Run it\n")
    folder = next(t for t in app.text_input if t.label.startswith("Folder"))
    folder.set_value(str(repository.path))
    next(b for b in app.button if b.label == "Compare").click().run()
    assert not app.exception
    assert app.subheader[0].value == "You agree on 1 of 1 commits with a type"


def test_a_folder_that_is_not_a_repository_is_explained(app, tmp_path):
    folder = next(t for t in app.text_input if t.label.startswith("Folder"))
    folder.set_value(str(tmp_path))
    next(b for b in app.button if b.label == "Compare").click().run()
    assert "not a git repository" in app.error[0].value


def test_without_ollama_the_page_says_how_to_get_it(app):
    assert any("ollama serve" in code.value for code in app.code)


def test_with_ollama_a_message_is_written(ollama):
    ollama.replies = [{"content": '{"subject": "guard the checkout"}'}]
    page = AppTest.from_file(str(PAGE), default_timeout=30).run()
    next(b for b in page.button if b.label == "Write it").click().run()
    assert not page.exception
    assert "fix: guard the checkout" in [code.value for code in page.code]


def test_with_ollama_the_chat_answers(ollama):
    ollama.replies = [{"content": "Hello."}]
    page = AppTest.from_file(str(PAGE), default_timeout=30).run()
    page.button_group[-1].set_value("Ask about commits").run()
    page.chat_input[0].set_value("hi").run()
    assert not page.exception
    assert [m.markdown[0].value for m in page.chat_message] == ["hi", "Hello."]


def test_the_page_opens_with_its_own_colours():
    assert "--server.port=8765" in arguments(8765)
    assert "--theme.base=dark" in arguments(8765)
    assert "--server.address=localhost" in arguments(8765)
