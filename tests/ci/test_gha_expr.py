"""The workflow expression evaluator models format() and string equality as Actions does."""
import pytest

from tests.ci import _gha_expr as gha


def test_format_substitutes_positional_values():
    assert gha.evaluate("format('Hello {0} {1} {2}', 'Mona', 'the', 'Octocat')", {}) == "Hello Mona the Octocat"
    assert gha.evaluate("format('{1}-{0}-{1}', 'a', 'b')", {}) == "b-a-b"


def test_format_unescapes_doubled_braces():
    assert gha.evaluate("format('{{Hello {0} {1} {2}!}}', 'Mona', 'the', 'Octocat')", {}) == "{Hello Mona the Octocat!}"
    assert gha.evaluate("format('{{0}} {{{0}}}', 'a')", {}) == "{0} {a}"


def test_format_stringifies_values_as_expressions_render_them():
    ctx = {"github": {"event": {"pull_request": {"number": 7}}}}
    assert gha.evaluate("format('{0}|{1}|{2}|{3}', true, null, 7, github.event.pull_request.number)", ctx) == "true||7|7"


def test_format_refuses_an_index_past_its_values():
    with pytest.raises(gha.Unsupported):
        gha.evaluate("format('{0}-{1}', 'a')", {})


@pytest.mark.parametrize(("body", "expected"), [
    ("/preview", True), ("/PREVIEW", True), ("/Preview", True), (" /preview", False), ("/preview\n", False),
    ("see /preview", False), ("/preview please", False), ("https://example.com/preview/x", False), ("", False),
    (None, False),
])
def test_string_equality_ignores_case_and_nothing_else(body, expected):
    # Unlike contains(), `==` compares the whole string: no substring match and no trimming.
    ctx = {"github": {"event": {"comment": {"body": body}}}}
    assert gha.evaluate("github.event.comment.body == '/preview'", ctx) is expected


@pytest.mark.parametrize("template", ["{0", "0}", "{}", "{x}", "{0:D}", "}{0}"])
def test_format_refuses_a_brace_that_is_neither_escaped_nor_a_placeholder(template):
    with pytest.raises(gha.Unsupported):
        gha.evaluate(f"format('{template}', 'a')", {})
