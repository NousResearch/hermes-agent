"""Shared GFM table → bullet conversion helpers."""

from gateway.platforms.helpers import (
    convert_table_to_bullets,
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

    def test_basic_table(self):
        text = (
            "| Player | Score |\n"
            "|--------|-------|\n"
            "| Alice  | 150   |\n"
            "| Bob    | 120   |"
        )
        out = convert_table_to_bullets(text)
        assert "**Alice**" in out
        assert "• Score: 150" in out
        assert "**Bob**" in out
        assert "• Score: 120" in out
        assert "• Player: Alice" not in out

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


