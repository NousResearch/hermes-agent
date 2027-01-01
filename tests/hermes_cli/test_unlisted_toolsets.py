"""Toolsets that are never a user switch (``UNLISTED_TOOLSETS``): the active context engine's tools, which come
with the engine picked in ``context.engine``, and the Discord adapter's ``discord``/``discord_admin``.

Every list users switch toolsets from leaves them out (``hermes tools`` checklist, ``hermes tools list`` /
enable / disable, the dashboard/Desktop REST list and toggle), while the real resolver still hands them to the
sessions that use them."""
from argparse import Namespace
from unittest.mock import patch

import pytest

from hermes_cli.config import load_config, save_config
from hermes_cli.tools_config import _configure_platforms, tools_disable_enable_command
from tools.toolsets import _get_platform_tools, resolve_toolset

UNLISTED = {"context_engine", "discord", "discord_admin"}


def _enabled(config: dict, platform: str) -> set[str]:
    return _get_platform_tools(config, platform, include_default_mcp_servers=False)


@pytest.mark.parametrize(
    "stale_off",
    [
        {"agent": {"disabled_toolsets": ["context_engine"]}},  # the old Desktop/dashboard toggle's suppression
        {"platform_toolsets": {"cli": ["web", "terminal"]}},  # a saved list the toggle left it out of
    ],
)
def test_an_active_context_engine_keeps_its_tools_whatever_an_old_toggle_saved(stale_off):
    config = {"context": {"engine": "lcm"}, **stale_off}

    assert "context_engine" in _enabled(config, "cli")
    # The built-in compressor has no engine tools to add.
    assert "context_engine" not in _enabled({**stale_off}, "cli")


@pytest.mark.parametrize("engine", ["compressor", "default", "Default", "", None])
def test_the_built_in_engine_and_its_legacy_aliases_add_no_engine_tools(engine):
    assert "context_engine" not in _enabled({"context": {"engine": engine}}, "cli")


def test_a_discord_session_keeps_the_discord_toolsets_it_opted_into_through_a_checklist_save():
    config = {"platform_toolsets": {"discord": ["hermes-discord"]}}
    assert {"discord", "discord_admin"} <= _enabled(config, "discord")
    assert {"discord", "discord_admin"}.isdisjoint(_enabled(config, "cli"))

    offered: list[str] = []

    def checklist(_title, labels, pre_selected, **_kwargs):
        offered.extend(labels)
        return set(pre_selected)

    with patch("hermes_cli.curses_ui.curses_checklist", side_effect=checklist), \
         patch("hermes_cli.tools_config.save_config"), \
         patch("hermes_cli.tools_config._configure_list"):
        _configure_platforms(config, ["discord"])

    assert offered, "the Discord checklist was not drawn"
    assert not [label for label in offered if "Discord" in label or "Context Engine" in label]
    # Re-saving the checklist the toolsets have no row in leaves the session's opt-in as it was.
    enabled = _enabled(config, "discord")
    assert {"discord", "discord_admin"} <= enabled
    tools = {name for ts in enabled for name in resolve_toolset(ts)}
    assert {"discord", "discord_admin"} <= tools


@pytest.mark.parametrize("action", ["enable", "disable"])
@pytest.mark.parametrize("name", sorted(UNLISTED))
def test_hermes_tools_enable_and_disable_refuse_an_unlisted_toolset(action, name, capsys):
    platform = "discord" if name.startswith("discord") else "cli"
    save_config({"context": {"engine": "lcm"}, "platform_toolsets": {"discord": ["hermes-discord"]}})
    before = _enabled(load_config(), platform)

    tools_disable_enable_command(Namespace(tools_action=action, names=[name], platform=platform))

    assert f"Unknown toolset '{name}'" in capsys.readouterr().out
    assert _enabled(load_config(), platform) == before


def test_hermes_tools_list_leaves_out_the_unlisted_toolsets(capsys):
    for platform in ("cli", "discord"):
        tools_disable_enable_command(Namespace(tools_action="list", platform=platform))
    listed = capsys.readouterr().out
    assert "web" in listed
    for name in UNLISTED:
        assert f"  {name}  " not in listed
