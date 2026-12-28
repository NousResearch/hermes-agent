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

    # Short dividers and a single bordered column still establish a table.
    for src, cols in (("| A | B |\n| :- | -: |\n| 1 | 22 |", 2), ("| A |\n| --- |\n| Alice |", 1)):
        rows = realign_markdown_tables(src).splitlines()
        assert len(rows) == 3 and len({len(row) for row in rows}) == 1
        assert len(split_table_row(rows[1])) == cols
    assert not is_table_divider("---")
    prose = "this | that\n| --- |"
    assert realign_markdown_tables(prose) == prose
    offsets = [_column_offsets(r) for r in body_rows]
    assert all(o == offsets[0] for o in offsets)

    # A missing-data row made entirely of placeholders is still a row.
    src = "| Name | Age |\n|------|-----|\n| --- | --- |\n| Bob | 25 |"
    rendered = realign_markdown_tables(src).splitlines()
    assert [split_table_row(row) for row in rendered[2:]] == [["---", "---"], ["Bob", "25"]]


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
    # First "Value:" line + at least one continuation indented by 2 spaces.
    value_idx = next(i for i, l in enumerate(lines) if l.startswith("Value:"))
    assert lines[value_idx + 1].startswith("  ")
    # Every line still fits the budget.
    for line in lines:
        assert wcswidth(line) <= 60

    for width in (12, 20, 24):
        rows = realign_markdown_tables(
            "Updated timestamp | ID\n--- | ---\n2026-12-27 | 42\n2026-12-28 | 43", width
        ).splitlines()
        assert all(wcswidth(line) <= width for line in rows)
        assert all(value in "\n".join(rows) for value in ("2026-12-27", "2026-12-28", "42", "43"))

    compact = realign_markdown_tables("A|B\n---|---\n1|2", 12).splitlines()
    assert all(wcswidth(line) <= 12 for line in compact)
    assert "1" in "".join(compact) and "2" in "".join(compact)

    # The first cluster that crosses the budget must move intact.
    word = "x" * 15 + "e\u0301" + "y" * 8
    lines = realign_markdown_tables(f"ID|B\n---|---\n{word}|data", 20).splitlines()
    assert any("e\u0301" in line for line in lines)
    assert all(wcswidth(line) <= 20 for line in lines)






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
