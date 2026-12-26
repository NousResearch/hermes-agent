"""utils.diff: a last line without a newline stays a diff line of its own. Regression for #175923."""

from __future__ import annotations

import pytest

from utils.diff import unified_diff_text

MARKER = "\\ No newline at end of file\n"


@pytest.mark.parametrize(("old", "new", "body"), [
    ("old", "new", f"@@ -1 +1 @@\n-old\n{MARKER}+new\n{MARKER}"),
    ("old", "old\n", f"@@ -1 +1 @@\n-old\n{MARKER}+old\n"),
    ("a\nend", "b\nend", f"@@ -1,2 +1,2 @@\n-a\n+b\n end\n{MARKER}"),
    ("", "new", f"@@ -0,0 +1 @@\n+new\n{MARKER}"),
    ("old\n", "new\n", "@@ -1 +1 @@\n-old\n+new\n"),
])
def test_marks_only_a_last_line_without_newline(old, new, body):
    assert unified_diff_text(old, new, fromfile="a/f", tofile="b/f") == f"--- a/f\n+++ b/f\n{body}"


@pytest.mark.parametrize("separator", ["\f", "\u2028", "\r"])
def test_other_line_separators_inside_a_file_are_not_marked(separator):
    diff = unified_diff_text(f"a{separator}b\n", f"a{separator}c\n", fromfile="a/f", tofile="b/f")
    assert MARKER not in diff


def test_equal_texts_have_no_diff():
    assert unified_diff_text("same", "same", fromfile="a/f", tofile="b/f") == ""
