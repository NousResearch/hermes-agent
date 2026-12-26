"""Unit tests for the Slack Block Kit renderer (pure function, no adapter)."""

import pytest

from plugins.platforms.slack.block_kit import (
    _inline_elements,
    MAX_BLOCKS,
    MAX_SECTION_TEXT,
    render_blocks,
    sanitize_blocks,
)


class TestRenderBlocksBasics:
    def test_empty_returns_none(self):
        assert render_blocks("") is None
        assert render_blocks("   \n  ") is None


    def test_header_becomes_header_block(self):
        blocks = render_blocks("# Title")
        assert blocks[0]["type"] == "header"
        assert blocks[0]["text"]["type"] == "plain_text"
        assert blocks[0]["text"]["text"] == "Title"

    def test_header_preserves_literal_markup_characters(self):
        blocks = render_blocks("# **SERVICE_US** `SA-03` _current status_ ***active***")

        assert blocks is not None
        assert blocks[0]["text"]["text"] == "SERVICE_US SA-03 current status active"

    def test_header_does_not_treat_identifier_underscores_as_emphasis(self):
        blocks = render_blocks("# SERVICE_US_EAST")

        assert blocks is not None
        assert blocks[0]["text"]["text"] == "SERVICE_US_EAST"

    def test_header_does_not_treat_double_identifier_underscores_as_strong(self):
        blocks = render_blocks("# SERVICE__US__EAST")

        assert blocks is not None
        assert blocks[0]["text"]["text"] == "SERVICE__US__EAST"

    def test_header_requires_matching_strong_delimiters(self):
        blocks = render_blocks("# **SERVICE_US__")

        assert blocks is not None
        assert blocks[0]["text"]["text"] == "**SERVICE_US__"

    def test_header_strips_valid_underscore_strong_markup(self):
        blocks = render_blocks("# __current status__")

        assert blocks is not None
        assert blocks[0]["text"]["text"] == "current status"

    def test_header_preserves_visible_link_and_mention_text(self):
        blocks = render_blocks(
            "# [docs_index](https://example.com/docs_index) "
            "<https://example.com/run_book|run_book> <mailto:qa_team@example.com> "
            "<#C123|dev_ops_alerts> <@U123> <!here>"
        )
        assert blocks is not None
        assert [block["type"] for block in blocks] == ["header"]
        assert blocks[0]["text"] == {
            "type": "plain_text",
            "text": (
                "docs_index run_book mailto:qa_team@example.com "
                "<#C123|dev_ops_alerts> <@U123> <!here>"
            ),
            "emoji": True,
        }

    def test_header_flattens_emphasis_around_inline_tokens(self):
        blocks = render_blocks(
            "# **See [docs_index](https://example.com) `*_ENV_*` <#C123|dev_ops>** \ufffc"
        )
        assert blocks is not None
        assert blocks[0]["text"]["text"] == "See docs_index *_ENV_* <#C123|dev_ops> \ufffc"

    def test_header_clamps_visible_text_and_skips_empty_markup(self):
        prefix = "SERVICE_US "
        blocks = render_blocks(f"# ***\n# **{prefix + 'x' * 150}**")
        assert blocks is not None
        assert [block["type"] for block in blocks] == ["header"]
        assert blocks[0]["text"]["text"] == prefix + "x" * (149 - len(prefix)) + "…"

    def test_header_preserves_shortcodes_and_visible_brackets(self):
        blocks = render_blocks(
            r"# **:white_check_mark: [[Fix] docs](https://e.com/:id:/url) "
            r"[\[16\] :tada:](https://e.com) `:id: *_code_*`**"
        )
        assert blocks[0]["text"]["text"] == ":white_check_mark: [Fix] docs [16] :tada: :id: *_code_*"


class TestNestedLists:
    def test_nested_bullets_produce_increasing_indent(self):
        md = "- a\n  - b\n    - c"
        blocks = render_blocks(md)
        rich = next(b for b in blocks if b["type"] == "rich_text")
        indents = [e["indent"] for e in rich["elements"] if e["type"] == "rich_text_list"]
        # true nesting: indent levels must strictly increase across the run
        assert indents == sorted(indents)
        assert max(indents) >= 2
        assert min(indents) == 0


class TestInlineFormatting:

    def test_identifiers_stay_literal_in_rich_text_body(self):
        identifiers = "build_status_report SERVICE__US__EAST"
        blocks = render_blocks(
            f"- {identifiers}\n\n> {identifiers}\n\n"
            f"| Name | Value |\n| --- | --- |\n| keys | {identifiers} |"
        )
        assert blocks is not None
        assert [block["type"] for block in blocks] == ["rich_text", "rich_text", "table"]
        expected = [{"type": "text", "text": identifiers}]
        assert blocks[0]["elements"][0]["elements"][0]["elements"] == expected
        assert blocks[1]["elements"][0]["elements"] == expected
        assert blocks[2]["rows"][1][1]["elements"][0]["elements"] == expected

    def test_rich_text_requires_matching_emphasis_delimiters(self):
        blocks = render_blocks(
            "- *star* _underscore_ __strong__ ___combined___ `build_status_report`\n"
            "- *mixed_ **not bold__"
        )
        assert blocks is not None
        formatted, malformed = blocks[0]["elements"][0]["elements"]
        assert [el for el in formatted["elements"] if el.get("style")] == [
            {"type": "text", "text": "star", "style": {"italic": True}},
            {"type": "text", "text": "underscore", "style": {"italic": True}},
            {"type": "text", "text": "strong", "style": {"bold": True}},
            {"type": "text", "text": "combined", "style": {"bold": True, "italic": True}},
            {"type": "text", "text": "build_status_report", "style": {"code": True}},
        ]
        assert malformed["elements"] == [{"type": "text", "text": "*mixed_ **not bold__"}]

    def test_slack_mrkdwn_link_in_bullet_becomes_link_element(self):
        """rich_text lists must parse Slack <url|label>, not emit it as text.

        rich_blocks turns markdown bullets into rich_text_list. rich_text does
        not interpret mrkdwn, so <url|text> has to become type=link.
        """
        blocks = render_blocks(
            "- <https://example.com/x|GitLab #1> — allow `in_progress`"
        )
        assert blocks is not None
        rich = next(b for b in blocks if b["type"] == "rich_text")
        els = rich["elements"][0]["elements"][0]["elements"]
        links = [e for e in els if e.get("type") == "link"]
        assert len(links) == 1
        assert links[0]["url"] == "https://example.com/x"
        assert links[0]["text"] == "GitLab #1"
        assert not any("<https://" in (e.get("text") or "") for e in els)
        assert any(e.get("style", {}).get("code") for e in els)

    def test_bracketed_markdown_label_becomes_link_element(self):
        """rich_text link text keeps a label's balanced/escaped brackets instead of leaving raw markdown."""
        blocks = render_blocks("- [[Fix] Harden tokens](https://e.com/1) and [\\[16\\]](https://e.com/2)")
        els = next(b for b in blocks if b["type"] == "rich_text")["elements"][0]["elements"][0]["elements"]
        links = [(e["url"], e["text"]) for e in els if e.get("type") == "link"]
        assert links == [("https://e.com/1", "[Fix] Harden tokens"), ("https://e.com/2", "[16]")]
        assert not any("](" in (e.get("text") or "") for e in els)

    def test_emoji_shortcodes_become_emoji_elements(self):
        """rich_text text is literal, so ``:name:`` must be an ``emoji`` element; code spans, link
        text/url and colon-separated prose (times, module paths) stay as written."""
        blocks = render_blocks(
            "- Done :white_check_mark: **bold :tada:** `:tada:` at 10:30:45 via pkg:mod:fn [:x: y](https://e.com/:x:/z)"
        )
        els = next(b for b in blocks if b["type"] == "rich_text")["elements"][0]["elements"][0]["elements"]
        assert [e["name"] for e in els if e["type"] == "emoji"] == ["white_check_mark", "tada"]
        assert {"type": "text", "text": ":tada:", "style": {"code": True}} in els
        assert {"type": "link", "url": "https://e.com/:x:/z", "text": ":x: y"} in els
        assert any("10:30:45 via pkg:mod:fn" in (e.get("text") or "") for e in els)

    @pytest.mark.parametrize("text", [
        "see https://e.com/a/:id:/edit", "![chart](https://e.com/plot?q=:id:)", '[Chart](https://e.com/plot?q=:id: "Plot")',
        "[Use `foo`](https://e.com?q=:id:)", "``a `b` :id: c``"])
    def test_shortcode_shapes_in_urls_and_code_stay_literal(self, text):
        section = _inline_elements(f"{text} :tada:")
        assert [e["name"] for e in section if e["type"] == "emoji"] == ["tada"]

    def test_long_unfinished_shortcode_is_linear(self):
        """A quadratic name match needs minutes on this input and trips the per-file timeout."""
        text = ":" + "a" * 200_000
        assert _inline_elements(text) == [{"type": "text", "text": text}]

    def test_slack_mentions_in_bullet_are_not_links(self):
        """Mentions must become mention elements, never link elements.

        rich_text does not interpret mrkdwn, so a token left as a text element
        renders literally in Slack (see #133315).
        """
        blocks = render_blocks("- ping <@U123> in <#C456>")
        assert blocks is not None
        els = blocks[0]["elements"][0]["elements"][0]["elements"]
        assert all(e.get("type") != "link" for e in els)
        assert {"type": "user", "user_id": "U123"} in els
        assert {"type": "channel", "channel_id": "C456"} in els
        assert not any("<@" in (e.get("text") or "") or "<#" in (e.get("text") or "") for e in els)


    def test_blank_line_separated_ordered_items_stay_in_one_list(self):
        """Regression: blank lines between ordered items must not reset numbering.

        Slack numbers each rich_text_list independently.  If blank lines break
        the list run, N items produce N separate lists each starting at 1.
        See: https://github.com/NousResearch/hermes-agent/issues/57076
        """
        md = "1. alpha\n\n1. beta\n\n1. gamma"
        blocks = render_blocks(md)
        rich = next(b for b in blocks if b["type"] == "rich_text")
        lists = [e for e in rich["elements"] if e["type"] == "rich_text_list"]
        # Must be ONE list with 3 items, not 3 separate single-item lists
        assert len(lists) == 1
        items = lists[0]["elements"]
        assert len(items) == 3


class TestSlackMentions:
    """Mention tokens must become rich_text user/channel/broadcast elements.

    Regression coverage for #133315: mentions inside rich_text (lists, quotes,
    table cells) were emitted as text elements, so Slack showed the raw token
    literally instead of a mention.
    """

    @staticmethod
    def _item_elements(blocks):
        rich = next(b for b in blocks if b["type"] == "rich_text")
        return rich["elements"][0]["elements"][0]["elements"]

    def test_channel_mention_with_label_keeps_only_the_id(self):
        blocks = render_blocks("- see <#C0C6N2RF5HS|general>")
        assert blocks is not None
        els = self._item_elements(blocks)
        assert {"type": "channel", "channel_id": "C0C6N2RF5HS"} in els
        assert not any("general" in (e.get("text") or "") for e in els)

    def test_broadcast_mentions_map_to_range(self):
        blocks = render_blocks("- <!here> <!channel> <!everyone>")
        assert blocks is not None
        els = self._item_elements(blocks)
        assert [e["range"] for e in els if e.get("type") == "broadcast"] == [
            "here",
            "channel",
            "everyone",
        ]

    def test_usergroup_mention_becomes_usergroup_element(self):
        blocks = render_blocks("- notify <!subteam^S0123ABC|@marketing> and <!subteam^S987XYZ>")
        assert blocks is not None
        els = self._item_elements(blocks)
        assert {"type": "usergroup", "usergroup_id": "S0123ABC"} in els
        assert {"type": "usergroup", "usergroup_id": "S987XYZ"} in els
        assert not any("marketing" in (e.get("text") or "") for e in els)

    def test_mention_label_with_underscores_is_not_split_by_italic(self):
        blocks = render_blocks("- see <#C1|dev_ops_alerts> and <!subteam^S1|@eng_team_x>")
        assert blocks is not None
        els = self._item_elements(blocks)
        assert {"type": "channel", "channel_id": "C1"} in els
        assert {"type": "usergroup", "usergroup_id": "S1"} in els
        assert not any(e.get("style") for e in els)
        assert not any("<" in (e.get("text") or "") for e in els)

    def test_mention_in_quote_becomes_mention_element(self):
        blocks = render_blocks("> ping <@U123> now")
        assert blocks is not None
        quote = blocks[0]["elements"][0]
        assert quote["type"] == "rich_text_quote"
        assert {"type": "user", "user_id": "U123"} in quote["elements"]

    def test_mention_in_table_cell_becomes_mention_element(self):
        blocks = render_blocks("| who | note |\n| --- | --- |\n| <@U123> | ok |")
        assert blocks is not None
        assert blocks[0]["type"] == "table"
        cell = blocks[0]["rows"][1][0]
        assert {"type": "user", "user_id": "U123"} in cell["elements"][0]["elements"]

    def test_unmatched_angle_token_is_preserved_as_text(self):
        # Not a mention and not an autolink: must survive verbatim, not vanish.
        blocks = render_blocks("- a <b> c")
        assert blocks is not None
        els = self._item_elements(blocks)
        assert "a <b> c" in "".join(e.get("text") or "" for e in els)

    def test_mention_inside_emphasis_preserves_styling_and_mention(self):
        # Regression: emphasis wrapping a mention must not be destroyed into literal delimiters
        blocks = render_blocks("- **ping <@U123> now**")
        assert blocks is not None
        els = self._item_elements(blocks)
        assert not any("**" in (e.get("text") or "") for e in els)
        assert {"type": "user", "user_id": "U123"} in els
        assert any(e.get("text") == "ping " and e.get("style", {}).get("bold") for e in els)
        assert any(e.get("text") == " now" and e.get("style", {}).get("bold") for e in els)

        # Italic
        blocks = render_blocks("- *ping <#C456>*")
        els = self._item_elements(blocks)
        assert not any("*" in (e.get("text") or "") for e in els)
        assert {"type": "channel", "channel_id": "C456"} in els
        assert any(e.get("text") == "ping " and e.get("style", {}).get("italic") for e in els)

        # Strike
        blocks = render_blocks("- ~~hi <!here>~~")
        els = self._item_elements(blocks)
        assert not any("~~" in (e.get("text") or "") for e in els)
        assert {"type": "broadcast", "range": "here"} in els
        assert any(e.get("text") == "hi " and e.get("style", {}).get("strike") for e in els)


class TestTables:
    def test_pipe_table_renders_native_table_block(self):
        md = (
            "| Name | Status |\n"
            "|------|--------|\n"
            "| a | ok |\n"
            "| b | fail |"
        )
        blocks = render_blocks(md)
        assert len(blocks) == 1
        assert blocks[0]["type"] == "table"
        rows = blocks[0]["rows"]
        # header + 2 body rows, 2 columns each
        assert len(rows) == 3
        assert all(len(r) == 2 for r in rows)
        # cells are rich_text carrying the values
        assert str(rows[0]).count("Name") == 1
        assert "fail" in str(rows[2])


    def test_oversized_table_falls_back_to_monospace(self):
        # 120 rows > MAX_TABLE_ROWS -> monospace rich_text fallback, not a table
        big = "| a | b |\n|---|---|\n" + "\n".join(f"| x{i} | y |" for i in range(120))
        blocks = render_blocks(big)
        assert blocks[0]["type"] == "rich_text"  # preformatted fallback
        assert blocks[0]["elements"][0]["type"] == "rich_text_preformatted"


    def test_escaped_pipe_not_a_column_separator(self):
        md = (
            "| Expr | Meaning |\n"
            "|------|--------|\n"
            "| a \\| b | or |"
        )
        blocks = render_blocks(md)
        assert blocks[0]["type"] == "table"
        # the escaped-pipe cell stays a single cell containing a literal pipe
        body = blocks[0]["rows"][1]
        assert len(body) == 2
        assert "|" in str(body[0])


class TestLimits:

    def test_too_many_blocks_returns_none(self):
        # 60 dividers => 60 blocks > MAX_BLOCKS => decline (caller uses text)
        md = "\n\n".join(["---"] * (MAX_BLOCKS + 10))
        assert render_blocks(md) is None


class TestEmptyContentGuards:
    """Empty content must never produce a Slack-rejected (invalid_blocks) payload.

    Slack rejects a rich_text_section / rich_text_preformatted /
    rich_text_quote whose ``elements`` is empty or contains a zero-length
    ``text`` element, and a ``header`` whose plain_text is empty. Each guard
    below corresponds to a real chat.postMessage rejection observed in
    production ("missing element" / "must be more than 0 characters").
    """

    @staticmethod
    def _assert_schema_valid(blocks):
        def walk(o):
            if isinstance(o, dict):
                if o.get("type") in (
                    "rich_text_section", "rich_text_preformatted", "rich_text_quote"
                ):
                    assert o.get("elements"), f"empty {o['type']} elements"
                if o.get("type") == "text":
                    assert len(o.get("text", "")) > 0, "zero-length text element"
                if o.get("type") == "header":
                    assert o["text"]["text"], "empty plain_text header"
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(blocks)

    def test_ragged_and_empty_table_cells_are_schema_valid(self):
        # Blank middle cell + ragged short row (padded with "") must not emit
        # an empty section or a 0-char text element.
        md = (
            "| x | y | z |\n"
            "| --- | --- | --- |\n"
            "| 1 |  | 3 |\n"   # blank middle cell
            "| 4 |"           # ragged row -> padded with empty cells
        )
        blocks = render_blocks(md)
        assert blocks[0]["type"] == "table"
        self._assert_schema_valid(blocks)

    def test_inline_triple_backtick_line_does_not_open_a_code_block(self):
        blocks = render_blocks("Install it with:\n\n```pip install foo```\n\nThen **configure** it.")
        assert blocks is not None and [b["type"] for b in blocks] == ["section"] * 3
        assert "configure" in blocks[2]["text"]["text"]

    def test_empty_code_fence_quote_and_list_item_are_schema_valid(self):
        # Empty fenced code block (common around empty tool output), blank
        # quote line, and empty list item must all stay schema-valid.
        md = "```\n```\n\n> \n\n- \n- real item"
        blocks = render_blocks(md)
        assert blocks is not None
        self._assert_schema_valid(blocks)


class TestSanitizeBlocks:
    """Outbound boundary clamp: one bad block must never fail the whole call.

    Regression coverage for the invalid_blocks / msg_too_long bug class
    (#56615 null column_settings, #62054 / #53693 >3000-char sections on
    approval chat.update after HTML-escaping inflation).
    """


    def test_oversized_section_text_is_clamped(self):
        blocks = [
            {"type": "section", "text": {"type": "mrkdwn", "text": "x" * 3500}},
        ]
        out = sanitize_blocks(blocks)
        assert len(out[0]["text"]["text"]) <= MAX_SECTION_TEXT
        assert out[0]["text"]["text"].endswith("…")

    def test_null_column_settings_entries_are_fixed(self):
        # #56615: Slack rejects null entries in table column_settings.
        table = {
            "type": "table",
            "rows": [[{"type": "rich_text", "elements": []}]],
            "column_settings": [None, {"align": "center"}, None],
        }
        out = sanitize_blocks([table])
        cs = out[0]["column_settings"]
        assert cs == [{}, {"align": "center"}]
        assert all(isinstance(c, dict) for c in cs)

    def test_all_null_column_settings_are_dropped(self):
        table = {
            "type": "table",
            "rows": [[{"type": "rich_text", "elements": []}]],
            "column_settings": [None, None],
        }
        out = sanitize_blocks([table])
        assert "column_settings" not in out[0]


class TestSplitTextFenceBalanced:
    """_split_text closes/reopens ``` fences at section chunk boundaries."""

    def test_fenced_split_every_chunk_balanced(self):
        from plugins.platforms.slack.block_kit import _split_text

        text = "```\n" + "\n".join("y" * 20 for _ in range(30)) + "\n```"
        chunks = _split_text(text, 100)
        assert len(chunks) >= 2
        for i, chunk in enumerate(chunks):
            assert chunk.count("```") % 2 == 0, (
                f"chunk {i} has unbalanced fences: {chunk[:60]!r}"
            )
