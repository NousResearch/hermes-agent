"""``<br>`` is the only line break a table cell can hold: every plain-text surface has to break there
instead of printing the tag, and code that merely mentions the tag has to stay as written."""

from io import StringIO

import pytest
from rich.console import Console

from cli import _render_final_assistant_content

TABLE = "| Day | Tasks |\n|---|---|\n| Mon | Write **tests**<br>Fix bug<br/>Ship |\n| Tue | Use `<br>` here |"


def _cli(mode):
    buf = StringIO()
    text = f"First line<br>second line\n\n{TABLE}\n\n```html\nkeep<br>me\n```"
    Console(file=buf, width=80, color_system=None).print(_render_final_assistant_content(text, mode=mode))
    return buf.getvalue()


@pytest.mark.parametrize("mode", ["strip", "render"])
def test_cli_breaks_cells_and_prose_but_not_code(mode):
    rows = [line.strip(" |") for line in _cli(mode).splitlines()]

    assert [rows.index(text) for text in ("First line", "Fix bug", "Ship")] == sorted(
        rows.index(text) for text in ("First line", "Fix bug", "Ship"))
    assert "second line" in rows
    assert any("Use <br> here" in row for row in rows) and "keep<br>me" in rows
    assert sum("<br" in row for row in rows) == 2


def _discord(text):
    from gateway.platforms.helpers import convert_table_to_bullets
    return convert_table_to_bullets(text)


def _slack(text):
    from plugins.platforms.slack.adapter import _wrap_markdown_tables
    return _wrap_markdown_tables(text)


def _signal(text):
    from plugins.platforms.signal.signal_format import markdown_to_signal
    return markdown_to_signal(text)[0]


@pytest.mark.parametrize("render", [_discord, _slack, _signal])
def test_chat_platform_tables_break_cells(render):
    shown = render(TABLE)

    assert "<br/>" not in shown and shown.count("<br>") == 1  # only the one inside code
    lines = [line.strip(" |•") for line in shown.splitlines()]
    assert lines.index("Fix bug") + 1 == lines.index("Ship")


@pytest.mark.parametrize("render", [_discord, _slack, _signal])
def test_chat_platform_table_headers_do_not_print_the_tag(render):
    assert "Next step" in render("| Name | Next<br>step |\n|---|---|\n| Ann | Ship |")


def test_table_too_wide_for_the_terminal_keeps_its_breaks():
    from agent.markdown_tables import mark_line_breaks, realign_markdown_tables
    shown = realign_markdown_tables(mark_line_breaks(TABLE), 20).splitlines()

    assert shown.index("  Fix bug") + 1 == shown.index("  Ship")


def test_bold_across_a_break_keeps_the_other_column_beside_it():
    shown = _signal("| Plan | Price |\n|---|---|\n| **Basic<br>Pro** | $10<br>$20 |").splitlines()

    assert any("Basic" in row and "$10" in row for row in shown)
    assert any("Pro" in row and "$20" in row for row in shown)


@pytest.mark.parametrize("text", [
    "````markdown\n```html\n<p>One<br>Two</p>\n```\n````",
    "[Way](https://example.com/?a=1&w=Paris|Lyon|Nice)<br>Continue",
])
def test_nested_code_and_marked_lines_that_are_no_table_keep_the_tag(text):
    buf = StringIO()
    Console(file=buf, width=80, color_system=None).print(_render_final_assistant_content(text, mode="strip"))

    assert "<br>" in buf.getvalue() and "\ue00b" not in buf.getvalue()


def test_streamed_table_without_outer_pipes_is_not_split_across_columns(monkeypatch):
    import cli
    from hermes_cli.cli_stream_mixin import CLIStreamMixin

    host = type("Host", (CLIStreamMixin,), {"final_response_markdown": "strip"})()
    printed = []
    monkeypatch.setattr(host, "_emit_stream_line", lambda row, source_row=None: printed.append(row), raising=False)
    host._emit_answer_line(host._mark_stream_breaks("Basic<br>Pro | $10<br>$20"))
    host._emit_answer_line(host._mark_stream_breaks("one<br>two"))

    assert cli and printed == ["Basic<br>Pro | $10<br>$20", "one", "two"]


@pytest.mark.parametrize("cell, lines", [
    ("2**10", ["2**10"]),
    ("`**kwargs`", ["`**kwargs`"]),
    ("2**10<br>`**kwargs`", ["2**10", "`**kwargs`"]),
    ("**Basic<br><br>Pro**", ["**Basic**", "", "**Pro**"]),
])
def test_stars_that_are_not_bold_across_a_break_are_left_alone(cell, lines):
    from agent.markdown_tables import split_cell_lines
    assert split_cell_lines(cell) == lines
