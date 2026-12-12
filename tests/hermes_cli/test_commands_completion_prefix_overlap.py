"""Tests for _prefix_completions exact-match retention when longer prefix siblings exist."""

from __future__ import annotations

from prompt_toolkit.document import Document

from hermes_cli.commands_completion import SlashCommandCompleter, _prefix_completions


class TestPrefixCompletionsOverlap:
    def test_sole_exact_match_is_still_skipped_when_skip_exact_true(self):
        rows = [("status", "Show status"), ("reauth", "Refresh SSO")]
        assert [c.text for c in _prefix_completions(rows, "status")] == []
        assert [c.text for c in _prefix_completions(rows, "STATUS")] == []

    def test_exact_match_is_kept_first_when_longer_prefix_sibling_exists(self):
        rows = [
            ("status-all", "Show every backend"),
            ("status", "Show active backend"),
            ("status-json", "Show JSON status"),
            ("reauth", "Refresh SSO"),
        ]
        items = list(_prefix_completions(rows, "status"))
        assert [(c.text, c.display_meta_text) for c in items] == [
            ("status", "Show active backend"),
            ("status-all", "Show every backend"),
            ("status-json", "Show JSON status"),
        ]

        # Case-insensitive partial preserves exact-first order and start_position.
        upper_items = list(_prefix_completions(rows, "STATUS"))
        assert [c.text for c in upper_items] == ["status", "status-all", "status-json"]
        assert all(c.start_position == -len("STATUS") for c in upper_items)

        # Duplicate exact rows are deduplicated while keeping the first metadata.
        dup_items = list(_prefix_completions([("status", "first"), ("status", "second"), ("status-all", "all")], "status"))
        assert [(c.text, c.display_meta_text) for c in dup_items] == [("status", "first"), ("status-all", "all")]

        # Empty partial lists all rows in order with start_position == 0.
        all_items = list(_prefix_completions(rows, ""))
        assert [c.text for c in all_items] == ["status-all", "status", "status-json", "reauth"]
        assert all(c.start_position == 0 for c in all_items)

    def test_skip_exact_false_keeps_sole_exact_and_exact_first(self):
        rows = [("status-all", "Show all"), ("status", "Show status")]
        assert [c.text for c in _prefix_completions([("status", "Show status")], "status", skip_exact=False)] == [
            "status"
        ]
        assert [c.text for c in _prefix_completions(rows, "status", skip_exact=False)] == [
            "status",
            "status-all",
        ]

    def test_slash_completer_preserves_exact_static_and_dynamic_siblings(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.commands_completion._personalities_from_cli_config",
            lambda: {
                "dev": "Short dev persona",
                "dev-ops": "DevOps persona",
                "helpful": "Helpful persona",
            },
        )
        completer = SlashCommandCompleter()
        items = list(completer.get_completions(Document("/personality dev"), None))
        assert [c.text for c in items] == ["dev", "dev-ops"]

        # Exact match with no longer sibling still yields empty.
        assert list(completer.get_completions(Document("/personality helpful"), None)) == []

        # Static SUBCOMMANDS branch also retains exact match first when a longer sibling exists.
        monkeypatch.setitem(
            __import__("hermes_cli.commands_completion", fromlist=["SUBCOMMANDS"]).SUBCOMMANDS,
            "/usage",
            ["all", "all-time", "today"],
        )
        static_items = list(completer.get_completions(Document("/usage all"), None))
        assert [c.text for c in static_items] == ["all", "all-time"]
