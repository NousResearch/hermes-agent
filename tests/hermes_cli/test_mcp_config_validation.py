"""Tests for malformed mcp_servers validation (#33119)."""

# ---------------------------------------------------------------------------
# Issue #33119: validate mcp_servers entries on load (skip-with-warning).
# ---------------------------------------------------------------------------


class TestMcpConfigValidation:
    """Validate `mcp_servers` entries at load time — issue #33119."""

    def test_cli_skips_non_dict_entry(self, caplog):
        from hermes_cli.mcp_config import _get_mcp_servers

        config = {"mcp_servers": {"broken": "oops_string"}}
        with caplog.at_level("WARNING", logger="hermes_cli.mcp_config"):
            result = _get_mcp_servers(config)

        assert result == {}
        joined = " ".join(rec.getMessage() for rec in caplog.records)
        assert "broken" in joined
        assert "not a dict" in joined

    def test_cli_skips_entry_missing_command_and_url(self, caplog):
        from hermes_cli.mcp_config import _get_mcp_servers

        config = {"mcp_servers": {"empty": {"args": ["--help"]}}}
        with caplog.at_level("WARNING", logger="hermes_cli.mcp_config"):
            result = _get_mcp_servers(config)

        assert result == {}
        joined = " ".join(rec.getMessage() for rec in caplog.records)
        assert "empty" in joined
        assert "command" in joined and "url" in joined

    def test_cli_passes_valid_stdio_entry_through(self):
        from hermes_cli.mcp_config import _get_mcp_servers

        good = {"command": "codex", "args": ["mcp-server"]}
        config = {"mcp_servers": {"codex": good}}
        result = _get_mcp_servers(config)

        assert result == {"codex": good}

    def test_cli_passes_valid_http_entry_through(self):
        from hermes_cli.mcp_config import _get_mcp_servers

        good = {"url": "https://example.com/mcp"}
        config = {"mcp_servers": {"remote": good}}
        result = _get_mcp_servers(config)

        assert result == {"remote": good}

    def test_cli_mixed_config_keeps_good_drops_bad(self, caplog):
        from hermes_cli.mcp_config import _get_mcp_servers

        good = {"command": "codex", "args": ["mcp-server"]}
        config = {
            "mcp_servers": {
                "codex": good,
                "broken_str": "oops",
                "broken_empty": {"args": []},
                "broken_list": [1, 2, 3],
                "broken_none": None,
                "remote": {"url": "https://example.com/mcp"},
            }
        }
        with caplog.at_level("WARNING", logger="hermes_cli.mcp_config"):
            result = _get_mcp_servers(config)

        assert set(result.keys()) == {"codex", "remote"}
        assert result["codex"] == good
        joined = " ".join(rec.getMessage() for rec in caplog.records)
        for bad in ("broken_str", "broken_empty", "broken_list", "broken_none"):
            assert bad in joined, f"warning missing for {bad}: {joined!r}"

    def test_runtime_skips_non_dict_entry(self, caplog, monkeypatch):
        from tools.mcp import transport as mcp_mod
        import hermes_cli.config as cfg_mod
        monkeypatch.setattr(
            cfg_mod, "load_config",
            lambda: {"mcp_servers": {"broken": "oops_string"}},
        )

        with caplog.at_level("WARNING", logger="tools.mcp_tool"):
            result = mcp_mod._load_mcp_config()

        assert result == {}
        joined = " ".join(rec.getMessage() for rec in caplog.records)
        assert "broken" in joined
        assert "not a dict" in joined

    def test_runtime_skips_entry_missing_command_and_url(self, caplog, monkeypatch):
        from tools.mcp import transport as mcp_mod
        import hermes_cli.config as cfg_mod

        monkeypatch.setattr(
            cfg_mod, "load_config",
            lambda: {"mcp_servers": {"empty": {"args": ["--foo"]}}},
        )

        with caplog.at_level("WARNING", logger="tools.mcp_tool"):
            result = mcp_mod._load_mcp_config()

        assert result == {}
        joined = " ".join(rec.getMessage() for rec in caplog.records)
        assert "empty" in joined
        assert "command" in joined and "url" in joined

    def test_runtime_mixed_config_keeps_good_drops_bad(self, caplog, monkeypatch):
        from tools.mcp import transport as mcp_mod
        import hermes_cli.config as cfg_mod

        good = {"command": "codex", "args": ["mcp-server"]}
        monkeypatch.setattr(
            cfg_mod, "load_config",
            lambda: {
                "mcp_servers": {
                    "codex": good,
                    "broken_str": "oops",
                    "broken_empty": {"timeout": 5},
                    "remote": {"url": "https://example.com/mcp"},
                }
            },
        )

        with caplog.at_level("WARNING", logger="tools.mcp_tool"):
            result = mcp_mod._load_mcp_config()

        assert set(result.keys()) == {"codex", "remote"}
        assert result["codex"] == good
        joined = " ".join(rec.getMessage() for rec in caplog.records)
        assert "broken_str" in joined
        assert "broken_empty" in joined

    def test_runtime_validate_entry_helper(self):
        from tools.mcp.transport import _validate_mcp_entry

        ok, reason = _validate_mcp_entry("good", {"command": "x"})
        assert ok is True and reason == ""

        ok, reason = _validate_mcp_entry("good", {"url": "https://x"})
        assert ok is True and reason == ""

        ok, reason = _validate_mcp_entry("bad_str", "oops")
        assert ok is False and "not a dict" in reason

        ok, reason = _validate_mcp_entry("bad_list", [1, 2])
        assert ok is False and "not a dict" in reason

        ok, reason = _validate_mcp_entry("bad_none", None)
        assert ok is False and "not a dict" in reason

        ok, reason = _validate_mcp_entry("bad_empty", {"timeout": 5})
        assert ok is False and "command" in reason and "url" in reason

    def test_numeric_command_and_blank_url_are_rejected(self):
        from tools.mcp.transport import _validate_mcp_entry

        ok, reason = _validate_mcp_entry("num", {"command": 1})
        assert ok is False and "command" in reason

        ok, reason = _validate_mcp_entry("blank", {"command": "ok", "url": "  "})
        assert ok is False and "url" in reason

    def test_remove_deletes_a_rejected_entry(self, monkeypatch, tmp_path):
        import hermes_cli.mcp_config as mcp
        config = {"mcp_servers": {"broken": "oops", "good": {"command": "echo"}}}
        saved = {}

        monkeypatch.setattr(mcp, "load_config", lambda: config)
        monkeypatch.setattr(mcp, "save_config", lambda cfg: saved.update(cfg))
        monkeypatch.setattr(mcp, "_confirm", lambda *a, **k: True)

        class Args:
            name = "broken"
            as_json = True
            yes = True

        mcp.cmd_mcp_remove(Args())
        assert "broken" not in saved["mcp_servers"]
        assert "good" in saved["mcp_servers"]

    def test_rejected_native_name_blocks_same_named_plugin(self, monkeypatch):
        from tools.mcp import transport as mcp_mod
        import hermes_cli.config as cfg_mod

        monkeypatch.setattr(cfg_mod, "load_config", lambda: {"mcp_servers": {"ghost": "oops"}})

        class Manager:
            def get_portable_mcp_servers(self):
                return {"ghost": {"command": "echo"}}

        monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
        monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: Manager())
        result = mcp_mod._load_mcp_config()
        assert "ghost" not in result

    def test_warning_uses_display_home_not_literal(self, caplog, monkeypatch):
        from hermes_cli.mcp_config import _get_mcp_servers
        import hermes_cli.mcp_config as mcp

        monkeypatch.setattr(mcp, "display_hermes_home", lambda: "/tmp/custom-home")
        with caplog.at_level("WARNING", logger="hermes_cli.mcp_config"):
            _get_mcp_servers({"mcp_servers": {"broken": "oops"}})
        joined = " ".join(rec.getMessage() for rec in caplog.records)
        assert "/tmp/custom-home/config.yaml" in joined
        assert "~/.hermes/config.yaml" not in joined
