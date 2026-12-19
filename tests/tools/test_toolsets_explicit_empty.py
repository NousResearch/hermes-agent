"""An explicitly saved empty toolset list must stay closed, plugin toolsets included (#171901)."""
from __future__ import annotations

import pytest

from tools.toolsets import _get_platform_tools

PLUGIN_TS = "mobile_device"


@pytest.fixture
def plugin_toolsets(monkeypatch):
    """A plugin toolset on this platform that is not in known_plugin_toolsets (it would
    otherwise be enabled by the "unknown plugin" rule), as in #171901."""
    monkeypatch.setattr("tools.toolsets._plugin_toolset_view", lambda: ({PLUGIN_TS}, {}))


def _config(names, known=None):
    return {"platform_toolsets": {"cli": names}, "known_plugin_toolsets": {"cli": known or []}}


def test_explicit_empty_list_does_not_widen_surface_with_plugin_toolset(plugin_toolsets):
    enabled = _get_platform_tools(_config([]), "cli")
    assert PLUGIN_TS not in enabled


def test_explicit_empty_list_closed_even_when_plugin_is_known_elsewhere(plugin_toolsets):
    # The case from #171901: the plugin shows up for another platform, so it is "known"
    # somewhere and the old code kept merging it for this one.
    enabled = _get_platform_tools(_config([], known=["a2a"]), "cli")
    assert PLUGIN_TS not in enabled


def test_explicit_list_with_plugin_toolset_keeps_it(plugin_toolsets):
    enabled = _get_platform_tools(_config([PLUGIN_TS]), "cli")
    assert PLUGIN_TS in enabled


def test_explicit_empty_list_stays_closed_without_plugins():
    # Control: nothing plugin-related, so the merged set is empty, not the platform default.
    enabled = _get_platform_tools(_config([]), "cli")
    assert enabled == set()


def test_explicit_empty_list_on_discord_stays_closed():
    # Discord is the platform with native (non-configurable) toolsets: an explicit
    # [] must not gain discord/discord_admin back through native recovery.
    enabled = _get_platform_tools(
        {"platform_toolsets": {"discord": []}}, "discord", include_default_mcp_servers=False
    )
    assert enabled == set()


def test_explicit_empty_list_skips_platform_native_recovery(monkeypatch):
    # Pin the boundary itself, not just today's platform table: recovery must not
    # run at all for an explicit empty list, so a future non-configurable native
    # toolset cannot widen it either.
    calls: list[str] = []
    monkeypatch.setattr(
        "tools.toolsets._recover_platform_native_toolsets",
        lambda enabled, platform, *, skip: calls.append(platform),
    )
    assert _get_platform_tools(_config([]), "cli") == set()
    assert calls == []


def test_nonempty_list_still_runs_platform_native_recovery(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        "tools.toolsets._recover_platform_native_toolsets",
        lambda enabled, platform, *, skip: calls.append(platform),
    )
    enabled = _get_platform_tools(_config(["web"]), "cli", include_default_mcp_servers=False)
    assert "web" in enabled
    assert calls == ["cli"]