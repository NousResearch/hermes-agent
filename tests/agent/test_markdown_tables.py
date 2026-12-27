"""Tests for `agent.markdown_tables.realign_markdown_tables`.

These cover the alignment guarantee on CJK / wide-character tables and
the conservative no-op behaviour on non-table input.
"""

from __future__ import annotations

from textwrap import dedent

from wcwidth import wcswidth

from agent.markdown_tables import (
    is_table_divider,
    looks_like_table_row,
    realign_markdown_tables,
    split_table_row,
)


def _column_offsets(line: str) -> list[int]:
    """Return the display-cell index of every ``|`` in ``line``."""

    cells: list[int] = []
    width = 0
    for ch in line:
        if ch == "|":
            cells.append(width)
        # wcswidth on a single char; clamp negatives.
        w = wcswidth(ch)
        width += w if w > 0 else 1
    return cells


# ---------------------------------------------------------------------------
# split_table_row / is_table_divider / looks_like_table_row
# ---------------------------------------------------------------------------


def test_split_strips_outer_pipes_and_trims():
    assert split_table_row("| a | b | c |") == ["a", "b", "c"]
    assert split_table_row("|配置|状态|") == ["配置", "状态"]
    assert split_table_row("a | b | c") == ["a", "b", "c"]
    assert split_table_row("| a ||") == ["a", ""]
    assert split_table_row("|| a |") == ["", "a"]
    assert split_table_row("|") == [""]


def test_split_keeps_pipes_inside_inline_code_spans():
    assert split_table_row("| Feature | `| table |` |") == [
        "Feature",
        "`| table |`",
    ]
    assert split_table_row("| `a|b` | `c|d` |") == ["`a|b`", "`c|d`"]


def test_split_keeps_escaped_pipes_in_their_cell():
    assert split_table_row(r"| left\|right | next |") == [r"left\|right", "next"]


def test_split_handles_code_spans_and_escaped_pipes_together():
    assert split_table_row(r"| `left|middle` | right\|also-right | end |") == [
        "`left|middle`",
        r"right\|also-right",
        "end",
    ]




def test_split_preserves_cells_when_backticks_pair_across_boundaries():
    # Regression for NousResearch/hermes-agent#151724 (kshitijk4poor).
    assert split_table_row("| don`t | it`s | 3 |") == ["don`t", "it`s", "3"]
    # A real code span still keeps its spaced pipe (review of #152466).
    assert split_table_row("| pipe | `ls | grep x` |") == ["pipe", "`ls | grep x`"]
    assert split_table_row("| x `a | b` | c |") == ["x `a | b`", "c"]
    assert split_table_row("| `--out | path | `x` |") == ["`--out", "path", "`x`"]
    assert split_table_row("| `` | x | `` |") == ["``", "x", "``"]
    # Code glued to the text around it (CJK has no spaces around inline code) is still code.
    assert split_table_row("| 2 | 运行`ps aux | grep py`即可 |") == ["2", "运行`ps aux | grep py`即可"]
    assert split_table_row("| 2 | run`ls | grep`now |") == ["2", "run`ls | grep`now"]


def test_split_contractions_beside_glued_code_with_any_whitespace_around_pipes():
    # Tabs, NBSP and ideographic spaces delimit cells like a plain space does.
    cells = ["don`t", "run`ls | grep`now", "it`s"]
    for sep in (" ", "\t", "\u00a0", "\u3000"):
        row = "| " + f"{sep}|{sep}".join(cells) + " |"
        assert split_table_row(row) == cells, repr(sep)
        padded = f"执行` ls{sep}|{sep}grep py `即可"
        assert split_table_row(f"| 命令 | {padded} | OK |") == ["命令", padded, "OK"]
        rendered = realign_markdown_tables("| a | b | c |\n| --- | --- | --- |\n" + row)
        assert split_table_row(rendered.splitlines()[-1]) == cells, repr(sep)
        assert split_table_row(f"| we`ll{sep}|{sep}|{sep}`| sort`{sep}|{sep}I`m |") == ["we`ll", "", "`| sort`", "I`m"]


def test_split_keeps_code_cell_whose_content_starts_or_ends_with_a_pipe():
    assert split_table_row("| cmd | `| grep py | wc -l` | note |") == ["cmd", "`| grep py | wc -l`", "note"]
    assert split_table_row("| cmd | `cat x | grep py |` | note |") == ["cmd", "`cat x | grep py |`", "note"]
    assert split_table_row(r"| \``a | b` | c |") == [r"\``a | b`", "c"]


def test_split_many_distinct_unmatched_backtick_runs():
    cells = ["`" * width for width in range(1, 160)]
    assert split_table_row("| " + " | ".join(cells) + " |") == cells


def test_looks_like_table_row():
    assert looks_like_table_row("| a | b |")
    assert looks_like_table_row("a | b | c")          # no leading pipe, ≥2 pipes
    assert not looks_like_table_row("not a table")
    assert not looks_like_table_row("a | b")          # one pipe, no leading pipe
    assert not looks_like_table_row("")


# ---------------------------------------------------------------------------
# realign_markdown_tables
# ---------------------------------------------------------------------------














# ---------------------------------------------------------------------------
# Vertical fallback for tables wider than the terminal
# ---------------------------------------------------------------------------




def test_horizontal_kept_when_table_fits():
    """A table that fits the terminal must keep the horizontal
    pipe-bordered rendering — vertical fallback only kicks in when
    soft-wrap is unavoidable."""

    src = dedent(
        """\
        | Name | Age |
        |------|-----|
        | Alice | 30 |
        | Bob | 25 |
        """
    )

    out = realign_markdown_tables(src, available_width=100)

    # Pipe-bordered rendering survives.
    body_rows = [ln for ln in out.split("\n") if ln.strip().startswith("|")]
    assert len(body_rows) == 4
    offsets = [_column_offsets(r) for r in body_rows]
    assert all(o == offsets[0] for o in offsets)


def test_vertical_fallback_wraps_long_cell_text_with_indent():
    src = dedent(
        """\
        | Key | Value |
        |-----|-------|
        | x | this value is long enough that wrapping the value to fit a narrow terminal width is required even in vertical mode |
        """
    )

    out = realign_markdown_tables(src, available_width=60)

    lines = out.split("\n")
    assert lines[0].startswith("Key: x")
    # First "Value:" line + at least one continuation indented by 2 cells (U+00A0 x2, not
    # plain spaces -- see _render_vertical's docstring on why).
    value_idx = next(i for i, l in enumerate(lines) if l.startswith("Value:"))
    assert lines[value_idx + 1].startswith("\u00a0\u00a0")
    # Every line still fits the budget (the 2 trailing hard-break spaces are invisible
    # at end-of-line, but still count toward wcswidth, so the budget already reserves them).
    for line in lines:
        assert wcswidth(line) <= 60


def test_vertical_fallback_survives_markdown_rendering():
    """The vertical fallback's line structure must survive once embedded in a larger
    document and rendered through rich.markdown.Markdown(): CommonMark collapses
    consecutive non-blank lines into one reflowed paragraph unless each line forces
    its own break. See the bug this guards against: a wide table rendered through the
    CLI's modern layout used to come out as one run-on line with no "Header: value"
    structure and the separator rule merged into the surrounding text."""
    from rich.console import Console
    from rich.markdown import Markdown
    from io import StringIO

    src = dedent(
        """\
        | Name | Description |
        |------|-------------|
        | alpha | a reasonably long description field goes here |
        | beta | another fairly long description text also goes here |
        """
    )
    out = realign_markdown_tables(src, available_width=50)

    # Structural check directly on the function's own output, independent of how a
    # particular Rich version happens to wrap a collapsed paragraph: every non-blank
    # line must carry the CommonMark hard break (two trailing spaces) that is the
    # actual fix here. Pre-fix code fails this immediately, unlike the rich-rendering
    # checks below, which a collapsed-but-still-two-line wrap can accidentally satisfy.
    for ln in out.split("\n"):
        if ln.strip():
            assert ln.endswith("  "), f"missing hard line break: {ln!r}"

    buf = StringIO()
    console = Console(file=buf, width=50, force_terminal=True, color_system="truecolor")
    console.print(Markdown(out), soft_wrap=False, width=50)
    rendered = buf.getvalue()

    # The two rows must stay on separate lines; a collapse merges "alpha" and "beta"
    # (and the separator rule) onto one line.
    lines_with_name = [ln for ln in rendered.split("\n") if "Name:" in ln]
    assert len(lines_with_name) == 2, rendered
    assert not any("alpha" in ln and "beta" in ln for ln in rendered.split("\n")), rendered
    # Two checks that specifically distinguish a real per-line render from a collapsed
    # paragraph that coincidentally wraps onto two lines (word-wrap alone can put
    # "alpha" and "beta" on separate lines without the hard breaks doing anything):
    # a collapsed render never starts a line exactly at "Name: beta" (it's always
    # preceded by trailing words from the "alpha" row on the same wrapped line), and a
    # collapsed render's separator rule always lands on the same wrapped line as a
    # "Name:" label instead of its own line.
    assert any(ln.strip().startswith("Name: beta") for ln in rendered.split("\n")), rendered
    assert not any("─" in ln and "Name:" in ln for ln in rendered.split("\n")), rendered


def test_vertical_fallback_strip_mode_has_no_markdown_markup():
    """display.final_response_markdown: strip never parses the output as Markdown --
    it prints the realigned text verbatim. With markdown_hard_breaks left on, the hard
    -break trailing spaces and the NBSP continuation indent the Markdown-rendering path
    needs would leak into that literal output as stray characters. markdown_hard_breaks
    =False must suppress both, using a plain space indent instead."""
    src = dedent(
        """\
        | Key | Value |
        |-----|-------|
        | x | this value is long enough that wrapping the value to fit a narrow terminal width is required even in vertical mode |
        """
    )

    out = realign_markdown_tables(src, available_width=60, markdown_hard_breaks=False)

    lines = out.split("\n")
    assert lines[0] == "Key: x"
    # No trailing hard-break spaces anywhere.
    assert not any(ln.endswith("  ") for ln in lines)
    # No NBSP continuation indent; a plain (non-breaking-free) indent is used instead,
    # and it is NOT stripped to nothing since this text is displayed verbatim.
    value_idx = next(i for i, l in enumerate(lines) if l.startswith("Value:"))
    assert lines[value_idx + 1].startswith("  ")
    assert "\u00a0" not in out
    for line in lines:
        assert wcswidth(line) <= 60




def test_multiple_tables_in_one_text():
    src = dedent(
        """\
        First:

        | 配置 | 值 |
        |------|----|
        | 通义 | 1 |

        Second:

        | model | n |
        |-------|---|
        | gpt   | 2 |
        """
    )
    out = realign_markdown_tables(src)
    # Each table block individually aligns.
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in out.split("\n"):
        if "|" in line:
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)

    assert len(blocks) == 2
    for block in blocks:
        offsets = [_column_offsets(row) for row in block]
        assert all(o == offsets[0] for o in offsets), (
            "block did not align:\n" + "\n".join(block)
        )
