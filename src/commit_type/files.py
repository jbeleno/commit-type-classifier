"""What a changed file is for, judging by its path."""

from __future__ import annotations

import re

_TEST_FOLDER = re.compile(
    r"(^|[/_.\-])(tests?|specs?|__tests__|testing|fixtures?)([/_.\-]|$)", re.I
)
_TEST_FILE = re.compile(r"(Test|Tests|Spec)\.\w+$")
_DOC_FOLDER = re.compile(r"(^|/)docs?/", re.I)
_DOC_EXTENSIONS = {"md", "mdx", "rst", "adoc", "txt"}

_UPKEEP_FOLDER = re.compile(r"(^|/)\.(github|gitlab|circleci|husky|changeset|vscode|devcontainer)/")
_UPKEEP_NAME = re.compile(
    r"(package(-lock)?|tsconfig[^/]*|lerna|renovate|composer)\.json5?"
    r"|go\.(mod|sum)|requirements[^/]*\.txt|changelog(\.\w+)?"
    r"|(makefile|dockerfile|jenkinsfile)[^/]*|gemfile|setup\.cfg|tox\.ini",
    re.I,
)
_UPKEEP_EXTENSIONS = {"yml", "yaml", "toml", "lock"}
# Settings written as code, such as .eslintrc.js, are changed for many reasons.
_CODE_EXTENSIONS = {"js", "cjs", "mjs", "ts", "py", "rb", "php", "go", "java"}

_SAME_LANGUAGE = dict.fromkeys(("jsx", "mjs", "cjs", "ts", "tsx", "mts", "cts", "vue"), "js")


def extension(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[-1].lower() if "." in name else "none"


def language(path: str) -> str:
    """The extension, counting the ones that hold the same language as one."""
    found = extension(path)
    return _SAME_LANGUAGE.get(found, found)


def is_test(path: str) -> bool:
    return bool(_TEST_FOLDER.search(path) or _TEST_FILE.search(path))


def is_doc(path: str) -> bool:
    return extension(path) in _DOC_EXTENSIONS or bool(_DOC_FOLDER.search(path))


def is_upkeep(path: str) -> bool:
    """Dependencies, continuous integration, builds and settings: files that hold no code."""
    name = path.rsplit("/", 1)[-1]
    kind = extension(path)
    if kind in _CODE_EXTENSIONS:
        return False
    return bool(
        _UPKEEP_FOLDER.search(path)
        or _UPKEEP_NAME.fullmatch(name)
        or kind in _UPKEEP_EXTENSIONS
        or name.startswith(".")
    )


# How often an answer has to agree with the author to be written without asking. A choice.
RIGHT_ENOUGH = 0.85

# How often authors declare each type for those files: average of the eight repositories where
# the rule was designed (docs/other-repositories.md).
SHARES: dict[str, dict[str, float]] = {
    "chore": {
        "feat": 0.009,
        "fix": 0.051,
        "docs": 0.015,
        "refactor": 0.004,
        "test": 0.009,
        "chore": 0.912,
    },
    "docs": {
        "feat": 0.0,
        "fix": 0.026,
        "docs": 0.754,
        "refactor": 0.0,
        "test": 0.0,
        "chore": 0.22,
    },
}


def decided_by(paths: list[str]) -> str | None:
    """The type that the files settle on their own, by what the type means."""
    if paths and all(map(is_upkeep, paths)):
        return "chore"
    if paths and all(is_doc(path) and extension(path) not in _CODE_EXTENSIONS for path in paths):
        return "docs"
    return None
