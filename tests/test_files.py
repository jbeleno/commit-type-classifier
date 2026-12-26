import pytest

from commit_type.files import decided_by, is_doc, is_test, is_upkeep, language


@pytest.mark.parametrize(
    ("path", "test", "doc", "upkeep"),
    [
        ("tests/test_cart.py", True, False, False),
        ("src/cart.spec.ts", True, False, False),
        ("src/CartTest.java", True, False, False),
        ("src/latest/contest.py", False, False, False),
        ("README.md", False, True, False),
        ("docs/conf.py", False, True, False),
        ("src/doctor.py", False, False, False),
        (".github/workflows/ci.yml", False, False, True),
        ("web/package.json", False, False, True),
        ("web/package.json.ts", False, False, False),
        ("Cargo.lock", False, False, True),
        ("CHANGELOG.md", False, True, True),
        (".gitignore", False, False, True),
        (".eslintrc.js", False, False, False),
        ("Dockerfile.dev", False, False, True),
        ("data/countries.json", False, False, False),
    ],
)
def test_a_path_says_what_the_file_is_for(path, test, doc, upkeep):
    assert (is_test(path), is_doc(path), is_upkeep(path)) == (test, doc, upkeep)


@pytest.mark.parametrize(
    ("paths", "label"),
    [
        (["README.md", "docs/guide.md"], "docs"),
        (["go.mod", "go.sum"], "chore"),
        (["CHANGELOG.md", "package.json"], "chore"),
        (["README.md", "package.json"], None),
        (["docs/conf.py"], None),
        (["README.md", "cart.py"], None),
        (["cart.py"], None),
        ([], None),
    ],
)
def test_files_without_code_decide_the_type(paths, label):
    assert decided_by(paths) == label


def test_languages_with_several_extensions_are_one():
    assert {language(f"a.{kind}") for kind in ("js", "jsx", "ts", "tsx", "vue")} == {"js"}
    assert language("Makefile") == "none"
    assert language("a.rs") == "rs"
