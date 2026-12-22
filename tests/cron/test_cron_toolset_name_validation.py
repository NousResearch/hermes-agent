"""A cron job's ``enabled_toolsets`` names are checked, not just its shape.

Before, ``["none"]`` or ``["files"]`` was stored as given and matched no toolset at run time. The
job ran with ZERO tools and still recorded ``last_status: "ok"``. For a message-only job the effect
reaches the recipient: with no tools offered a reasoning model can end its turn with empty
``content``, and the reasoning-only promote path (``agent/turn_final_response.py``) delivers its
planning monologue as the answer. An explicit ``[]`` stays the zero-toolset allowlist (#82010).
"""

from __future__ import annotations

import pytest

from cron.jobs import _CREATE_FIELD_NORMALIZERS, _UPDATE_FIELD_NORMALIZERS, _normalize_enabled_toolsets
from cron.scheduler import _resolve_cron_enabled_toolsets

CFG = {"mcp_servers": {"notes": {"command": "x", "enabled": False}}}


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    """Store-time checks read the user's config for configured MCP servers."""
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: CFG)


class TestStoreTime:
    def test_unknown_name_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown toolset"):
            _normalize_enabled_toolsets(["definitely_not_a_toolset"])

    def test_every_unknown_name_is_reported(self):
        with pytest.raises(ValueError) as exc:
            _normalize_enabled_toolsets(["terminal", "bogus_one", "bogus_two"])
        assert "bogus_one" in str(exc.value) and "bogus_two" in str(exc.value)
        assert "terminal" not in str(exc.value).split("in enabled_toolsets")[0]

    def test_none_as_a_stand_in_for_no_tools_gets_a_hint(self):
        with pytest.raises(ValueError, match='"none" is not a toolset name'):
            _normalize_enabled_toolsets(["none"])

    def test_plural_gets_a_did_you_mean(self):
        with pytest.raises(ValueError, match=r"Did you mean \['file'\]"):
            _normalize_enabled_toolsets(["files"])

    def test_valid_unset_and_explicit_empty_pass_through(self):
        assert _normalize_enabled_toolsets(["file", "terminal"]) == ["file", "terminal"]
        assert _normalize_enabled_toolsets(None) is None
        assert _normalize_enabled_toolsets([]) == []
        assert _normalize_enabled_toolsets([" ", ""]) == []

    @pytest.mark.parametrize("name", ["no_mcp", "notes", "mcp-notes", "hermes-cli"])
    def test_names_the_resolver_accepts_are_not_typos(self, name):
        """The sentinel, a configured (here disabled) MCP server by bare or ``mcp-`` name and a
        ``hermes-<platform>`` bundle are all real selections."""
        assert _normalize_enabled_toolsets([name]) == [name]

    def test_create_and_update_both_validate(self):
        for table in (_CREATE_FIELD_NORMALIZERS, _UPDATE_FIELD_NORMALIZERS):
            with pytest.raises(ValueError, match="Unknown toolset"):
                table["enabled_toolsets"](["nope_not_real"])

    def test_unreadable_config_does_not_block_storing(self, monkeypatch):
        def boom():
            raise OSError("config.yaml unreadable")

        monkeypatch.setattr("hermes_cli.config.load_config", boom)
        assert _normalize_enabled_toolsets(["whatever"]) == ["whatever"]


class TestRunTime:
    """Jobs stored before the check existed (or hand-edited in jobs.json) can still carry junk."""

    def test_all_unknown_refuses_the_run(self):
        with pytest.raises(RuntimeError, match="names no known toolset"):
            _resolve_cron_enabled_toolsets({"id": "j1", "enabled_toolsets": ["none"]}, CFG)

    def test_all_unknown_is_not_widened_to_the_platform_default(self, monkeypatch):
        monkeypatch.setattr(
            "tools.toolsets._get_platform_tools",
            lambda *a, **k: pytest.fail("a refused per-job list must not consult the platform default"),
        )
        with pytest.raises(RuntimeError):
            _resolve_cron_enabled_toolsets({"id": "j1", "enabled_toolsets": ["files"]}, CFG)

    def test_a_typo_beside_a_real_name_costs_only_the_typo(self, caplog):
        with caplog.at_level("ERROR", logger="cron.toolset_names"):
            result = _resolve_cron_enabled_toolsets(
                {"id": "j1", "enabled_toolsets": ["nonexistent_ts", "terminal"]}, {"mcp_servers": {}})
        assert result == ["terminal"]
        assert "nonexistent_ts" in caplog.text and "hermes cron edit j1" in caplog.text

    def test_explicit_empty_list_stays_zero_toolsets(self):
        assert _resolve_cron_enabled_toolsets({"id": "j1", "enabled_toolsets": []}, CFG) == []

    def test_known_names_pass_through_untouched(self):
        assert _resolve_cron_enabled_toolsets(
            {"id": "j1", "enabled_toolsets": ["terminal", "no_mcp"]}, CFG) == ["terminal"]
