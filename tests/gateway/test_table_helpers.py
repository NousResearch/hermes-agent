"""Shared GFM table conversion helpers: bullet groups and aligned code blocks."""

import pytest
from wcwidth import wcswidth

from gateway.platforms.helpers import (
    CODE_BLOCK_TABLE_MAX_WIDTH,
    convert_table_to_bullets,
    convert_table_to_code_block,
)




class TestConvertTableToBullets:

    def test_inline_flags_do_not_displace_the_last_column(self):
        for flags in ("use`re.I\t|\tre.M`", "run`ll\u00a0|\u00a0grep`",
                      "use`re.I\u00a0|\u00a0re.M`here", "run`ll\t|\tgrep py`now",
                      "use`s.isalpha()\u00a0|\u00a0s.isdigit()`here", "run`  ls | wc -l  `now"):
            table = ("| Name | Flags | Status |\n| --- | --- | --- |\n"
                     f"| One | plain | ok |\n| Two | {flags} | KEEP |")
            rendered = convert_table_to_bullets(table)
            assert f"• Flags: {flags}" in rendered
            assert "• Status: KEEP" in rendered

            # A later inline-code cell must not claim the glued closer (Greptile on #170904).
            rendered = convert_table_to_bullets(f"| Flags | Code |\n| --- | --- |\n| plain | ok |\n| {flags} | `x` |")
            assert "• Code: `x`" in rendered and f"**{flags}**" in rendered

        labeled = ("| Flags | Status |\n| --- | --- |\n"
                   "| Sam`ll attend | we`ll see | ok |\n| Two | plain | KEEP |")
        assert "• Status: KEEP" in convert_table_to_bullets(labeled)

    def test_three_column_table(self):
        text = (
            "| Name | Age | City |\n"
            "|:-----|----:|:----:|\n"
            "| Ada  |  30 | NYC  |"
        )
        out = convert_table_to_bullets(text)
        assert "**Ada**" in out
        assert "• Name: Ada" not in out
        assert "• Age: 30" in out
        assert "• City: NYC" in out
        assert "**Ada**\n• Age: 30\n• City: NYC" in out

    def test_row_label_column(self):
        text = (
            "|        | Score | Rank |\n"
            "|--------|-------|------|\n"
            "| Alice  | 150   | 1    |\n"
            "| Bob    | 120   | 2    |"
        )
        out = convert_table_to_bullets(text)
        assert "**Alice**" in out
        assert "• Score: 150" in out
        assert "• Rank: 1" in out
        assert "**Alice**\n• Score: 150\n• Rank: 1" in out

    def test_bare_pipe_table(self):
        text = "head1 | head2\n--- | ---\na | b\nc | d"
        out = convert_table_to_bullets(text)
        assert "**a**" in out
        assert "• head1: a" not in out
        assert "• head2: b" in out

    def test_code_span_pipes_keep_both_backticks_in_bullet(self):
        text = "| Feature | Example |\n|---------|---------|\n| Table | `| table |` |"

        out = convert_table_to_bullets(text)

        assert "• Example: `| table |`" in out

    def test_escaped_pipe_stays_in_bullet_cell(self):
        text = "| Feature | Example |\n|---------|---------|\n| Route | left\\|right |"

        out = convert_table_to_bullets(text)

        assert "• Example: left\\|right" in out


def _grid(text: str) -> list[list[str]]:
    """Cells of an aligned code-block table without pipes in its values, divider dropped."""
    lines = text.split("\n")
    assert lines[0] == "```" and lines[-1] == "```"
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[1:-1] if "---" not in line]


class TestConvertTableToCodeBlock:

    def test_columns_are_aligned_in_a_code_block(self):
        out = convert_table_to_code_block("Results:\n\n| 名前 | Score |\n|---|---|\n| 中文 | 95 |\n| Bo | 8 |\n\nDone.")

        table = out.removeprefix("Results:\n\n").removesuffix("\n\nDone.")
        assert _grid(table) == [["名前", "Score"], ["中文", "95"], ["Bo", "8"]]
        assert len({wcswidth(line) for line in table.split("\n")[1:-1]}) == 1

    @pytest.mark.parametrize("cell, shown", [
        (r"a\|b", "a|b"),
        ("`ls | wc`", "`ls | wc`"),
        ("2**10 and 3**4", "2**10 and 3**4"),
        ("`f(**kw)`", "`f(**kw)`"),
        ("**bold** text", "bold text"),
    ])
    def test_cell_text_survives_with_its_neighbour(self, cell, shown):
        out = convert_table_to_code_block(f"| Expr | Score |\n|---|---|\n| {cell} | 97 |")

        assert out.startswith("```\n")
        row = out.split("\n")[3]
        assert row.startswith(f"| {shown} ") and row.endswith("| 97    |")

    @pytest.mark.parametrize("header", ["| Speed | Cost |", "Speed | Cost"])
    def test_row_label_column_keeps_values_under_their_headers(self, header):
        out = convert_table_to_code_block(f"{header}\n|---|---|\n| Alpha | 10 | 20 |\n| Beta | 30 | 40 |")

        assert _grid(out) == [["", "Speed", "Cost"], ["Alpha", "10", "20"], ["Beta", "30", "40"]]

    def test_cell_line_break_becomes_a_further_row(self):
        out = convert_table_to_code_block("| A | B |\n|---|---|\n| x<br>y | 2 |")

        assert _grid(out) == [["A", "B"], ["x", "2"], ["y", ""]]

    @pytest.mark.parametrize("cell", [
        "x" * CODE_BLOCK_TABLE_MAX_WIDTH, "[docs](https://example.com)", "<@123>", "<#456>", "<t:1700000000:R>",
        "<:ok:789>", "a ``` b"])
    def test_cells_a_code_block_would_break_use_bullets(self, cell):
        table = f"| Name | Value |\n|---|---|\n| One | {cell} |"

        assert convert_table_to_code_block(table) == convert_table_to_bullets(table)

    def test_layout_is_chosen_per_table(self):
        small = "| A | B |\n|---|---|\n| 1 | 2 |"
        wide = f"| A | B |\n|---|---|\n| 1 | {'w' * CODE_BLOCK_TABLE_MAX_WIDTH} |"
        prose = "word " * 1000

        out = convert_table_to_code_block(f"{prose}\n\n{small}\n\n{wide}")

        assert out == f"{prose}\n\n{convert_table_to_code_block(small)}\n\n{convert_table_to_bullets(wide)}"
        assert out.count("```") == 2

    def test_wide_row_with_more_cells_than_bullets_can_label_loses_nothing(self):
        values = [f"value-{i}-" + "x" * CODE_BLOCK_TABLE_MAX_WIDTH for i in range(4)]
        table = f"| A | B |\n|---|---|\n| 1 | 2 |\n| {' | '.join(values)} |"

        out = convert_table_to_code_block(table)

        assert all(value in out for value in values)

    @pytest.mark.parametrize("long_row", ["| 1 | 2 | " + "x" * 1900 + " |", "|" + " 1 |" * 400],
                             ids=["long-cell", "many-columns"])
    def test_one_oversized_row_does_not_pad_every_other_row(self, long_row):
        table = "| A | B |\n|---|---|\n" + "| 1 | 2 |\n" * 200 + long_row

        assert len(convert_table_to_code_block(table)) <= len(table) + len("```\n\n```")

    @pytest.mark.parametrize("text", [
        "```\n| A | B |\n|---|---|\n| 1 | 2 |\n```",
        "````markdown\n```\n| A | B |\n|---|---|\n| 1 | 2 |\n```\n````",
        "a | b\n\n---\n\nplain",
        "",
    ])
    def test_fenced_examples_and_prose_are_untouched(self, text):
        assert convert_table_to_code_block(text) == text
