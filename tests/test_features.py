import pytest

from commit_type.diff import Diff
from commit_type.features import MAX_CODE_CHARACTERS, tokens

DIFF = """diff --git a/src/userLogin.py b/src/userLogin.py
--- a/src/userLogin.py
+++ b/src/userLogin.py
@@ -1,2 +1,3 @@
 import os
-old_name = 1
+new_name = 2
+# explain
"""


def test_the_words_of_the_message_come_first():
    assert tokens("Add the login", "")[:3] == ["first:add", "word:add", "word:the"]


def test_the_answer_never_travels_inside_the_message():
    found = tokens("cart (#3)\n\n* fix: empty cart", "")
    assert "word:fix" not in found
    assert "word:empty" in found


def test_a_diff_becomes_readable_facts():
    found = tokens("", DIFF)
    assert {"language:py", "path:user", "path:login", "tests:none", "files:1"} <= set(found)
    assert {"added:1", "removed:1", "balance:3", "+:new_name", "-:old_name"} <= set(found)
    assert "+:<comment>" in found


def test_file_headers_are_not_counted_as_lines():
    parsed = Diff(DIFF)
    assert (len(parsed.added), len(parsed.removed)) == (2, 1)


def test_a_huge_diff_does_not_drown_the_message():
    line = "+some_name = other_name\n"
    found = tokens("add it", DIFF + line * 100_000)
    assert sum(token == "+:some_name" for token in found) < MAX_CODE_CHARACTERS / 20
    assert "added:5" in found


@pytest.mark.parametrize("diff", ["", "   \n", "Binary files differ", "not a diff at all"])
def test_anything_can_be_a_diff(diff):
    assert all(isinstance(token, str) for token in tokens("x", diff))
