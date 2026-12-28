"""Shared GFM table → bullet conversion helpers."""

from collections import Counter
import random
import re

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


def test_no_cell_is_lost_on_whatsapp_or_signal():
    """Repeated values, short and long rows, links in any column: every body cell reaches the reader."""
    from gateway.platforms.whatsapp_common import WhatsAppBehaviorMixin
    from plugins.platforms.signal.signal_format import markdown_to_signal

    rng = random.Random(1227)
    pool = ["Berlin", "Jan", "PAID", "3", "", "a longer note about the trip",
            "https://example.com/_release_/notes", "https://example.org/a-very-long-path-for-a-phone-screen"]
    for _ in range(400):
        width = rng.randint(2, 4)
        rows = [[rng.choice(pool) for _ in range(rng.randint(2, width + 2))] for _ in range(rng.randint(1, 4))]
        table = "\n".join("| " + " | ".join(cells) + " |"
                          for cells in [[f"H{i}" for i in range(width)], ["---"] * width, *rows])
        cells = Counter(cell for row in rows for cell in row if cell)
        for rendered in (WhatsAppBehaviorMixin().format_message(table), markdown_to_signal(table)[0]):
            text = " ".join(rendered.split())
            for cell, count in cells.items():
                assert len(re.findall(rf"(?<![\w/]){re.escape(cell)}(?![\w/-])", text)) >= count, (cell, table, rendered)


def test_operators_and_wildcards_are_not_markup():
    from gateway.platforms.helpers import fence_markdown_tables

    text = fence_markdown_tables("| **Key** | Value |\n|---|---|\n| size | 2**10 + 3**4 |\n| path | src/**/a/**/b |", 40)
    assert "2**10 + 3**4" in text and "src/**/a/**/b" in text and "**Key**" not in text


def test_repeated_and_overflow_cells_stay_labelled():
    assert convert_table_to_bullets(
        "| From | To | Route |\n|---|---|---|\n| Berlin | Berlin | https://example.com |"
    ) == "**Berlin**\n• To: Berlin\n• Route: https://example.com"
    assert convert_table_to_bullets(
        "| Date | Ref |\n|---|---|\n| Jan | A1 |\n| Feb | B2 | PAID |"
    ) == "**Jan**\n• Ref: A1\n\n**Feb**\n• Ref: B2\n• PAID"


def test_link_table_cells_carry_no_stray_markup():
    from gateway.platforms.whatsapp_common import WhatsAppBehaviorMixin
    from plugins.platforms.signal.signal_format import markdown_to_signal

    table = "| Item | Link |\n|---|---|\n| **Lamp** | [mail](mailto:a-long-address-for-orders@example.com) |"
    assert WhatsAppBehaviorMixin().format_message(table) == (
        "*Lamp*\n• Link: mail (mailto:a-long-address-for-orders@example.com)")
    assert markdown_to_signal(table)[0].startswith("Lamp\n• Link: ")
