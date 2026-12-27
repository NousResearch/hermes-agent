"""A whole-line old_string ends in a newline; the matched line may not (end of file, CRLF, drift)."""
import pytest

from tools.builtin.files.fuzzy import fuzzy_find_and_replace
from tools.skill_manager_batch import _stale_match_error


class TestTrailingNewlineIsALineEnd:
    """A trailing newline in old_string ends its last line; it never asks for a blank line."""

    @pytest.mark.parametrize("content, old, new, expected", [
        # whole-line copy of a line with trailing-whitespace drift, followed by a non-blank line
        ("def f():\n    x = 1  \n    y = 2\n", "    x = 1\n", "    x = 3\n", "def f():\n    x = 3\n    y = 2\n"),
        # multi-line block, next line non-blank: matched by line_trimmed, indentation kept
        ("class A:\n    def foo():\n        return 1\n    def bar():\n",
         "def foo():\n    return 1\n", "def foo():\n    return 42\n",
         "class A:\n    def foo():\n        return 42\n    def bar():\n"),
        # unterminated final line: matches, and no newline is invented
        ("a\n  b  ", "b\n", "B\n", "a\n  B"),
        # an indented last line sent without its indentation: added lines are indented too
        ("def f():\n    return 1", "return 1\n", "x = 2\nreturn x\n", "def f():\n    x = 2\n    return x"),
        # last lines of a file with no final newline, copied as whole lines
        ("import os\n\ndef main():\n    print('hi')", "def main():\n    print('hi')\n",
         "def main():\n    print('bye')\n", "import os\n\ndef main():\n    print('bye')"),
        # an explicit CRLF pattern on an unterminated end leaves no stray CR
        ("a\r\nlast", "last\r\n", "LAST\r\n", "a\r\nLAST"),
        # unicode_normalized at an unterminated end keeps the file's quotes and dash
        ("a\n\u201chi\u201d \u2014 x", '"hi" -- x\n', '"hi" -- y\n', "a\n\u201chi\u201d \u2014 y"),
    ])
    def test_whole_line_edit_matches_without_a_following_blank_line(self, content, old, new, expected):
        result, count, strategy, err = fuzzy_find_and_replace(content, old, new)
        assert (err, count, result) == (None, 1, expected), strategy

    def test_every_whole_line_copy_counts_toward_ambiguity(self):
        """Base saw only the copy followed by a blank line and silently edited it."""
        content = " a \nfoo\na \n\na \nb\n"
        result, count, _strategy, err = fuzzy_find_and_replace(content, "a\n", "X\n")
        assert count == 0 and "Found 3 matches" in err and result == content
        result, count, _strategy, err = fuzzy_find_and_replace(content, "a\n", "X\n", replace_all=True)
        assert (err, count, result) == (None, 3, " X\nfoo\nX\n\nX\nb\n")
        # overlapping windows over repeated rows are replaced once each, never spliced into each other
        result, count, _strategy, err = fuzzy_find_and_replace("r\nr\nr\nz\n", "r\nr \n", "N\nr\n", replace_all=True)
        assert (err, count, result) == (None, 1, "N\nr\nr\nz\n")
        # a copy on a last line with no newline counts too, beside an exact copy
        result, count, _strategy, err = fuzzy_find_and_replace("a\nfoo\na", "a\n", "X\n")
        assert count == 0 and "Found 2 matches" in err and result == "a\nfoo\na"
        result, count, _strategy, err = fuzzy_find_and_replace("a\r\nfoo\r\na", "a\n", "X\n", replace_all=True,
                                                               keep_line_endings=True)
        assert (err, count, result) == (None, 2, "X\r\nfoo\r\nX")
        # CRLF file (#124166): only the copy followed by a blank line used to match, and was edited
        crlf = "retries = 3\r\nconnect()\r\n\r\nretries = 3\r\n\r\nrun()\r\n"
        result, count, _strategy, err = fuzzy_find_and_replace(crlf, "retries = 3\n", "retries = 5\n")
        assert count == 0 and "Found 2 matches" in err and result == crlf

    def test_v4a_blank_row_stays_a_row(self):
        """V4A joins hunk rows, so there a trailing newline names a blank row the file must have."""
        content = "x = 1  \nq\nx = 1  \n\ny\n"
        result, count, _strategy, err = fuzzy_find_and_replace(
            content, "x = 1\n", "x = 2\n", keep_line_endings=True, kept_lines=[None, 1])
        assert (err, count, result) == (None, 1, "x = 1  \nq\nx = 2\n\ny\n")
        result, count, _strategy, _err = fuzzy_find_and_replace(
            "x = 1  \ny\n", "x = 1\n", "x = 1", keep_line_endings=True, kept_lines=[0])
        assert (count, result) == (0, "x = 1  \ny\n")

    @pytest.mark.parametrize("content, old, new", [
        ("timeout_read = 30\nmid\ntimeout_send = 30\nend\n", "timeout_read = 30\n", "x = 1\n"),
        ("[a]\ntimeout_read = 30\n[end]\nmid\n[a]\ntimeout_send = 30\n[end]\nz\n",
         "[a]\ntimeout_read = 30\n[end]\n", "[b]\n[end]\n"),
    ], ids=["line", "block"])
    def test_resent_edit_leaves_a_similar_passage_alone(self, content, old, new):
        landed, count, _strategy, _err = fuzzy_find_and_replace(content, old, new)
        assert count == 1
        again, count, _strategy, _err = fuzzy_find_and_replace(landed, old, new)
        assert (count, again) == (0, landed)

    def test_skill_batch_still_refuses_a_replaced_passage(self):
        """The batch guard reads old_string like the matcher, so a lookalike line is not edited instead."""
        old = "Always run the tests first.\n"
        before = "Always run the tests first.  \nmid\nAlways run the tests fast.\n\nend\n"
        content = before.replace("Always run the tests first.  \n", "Never skip linting.\n")
        _result, count, strategy, _err = fuzzy_find_and_replace(content, old, "X\n")
        assert (count, strategy) == (1, "context_aware")
        assert _stale_match_error([before], content, old, strategy)
