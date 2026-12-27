
"""Regression test: the TUI launcher must not spend time on plugin discovery.

`hermes --tui` just spawns a Node process; the spawned tui_gateway backend
performs its own plugin discovery. Running discover_plugins() in the
launcher added ~0.5s to every `hermes --tui` startup for work the backend
then redoes. Plain chat and editors (acp) leave it to the gateway too.
"""

from __future__ import annotations

from argparse import Namespace
import sys
import types

import pytest

from hermes_cli import main as main_mod
from hermes_cli import mcp_startup


def _install_discover_spy(monkeypatch):
    calls = []

    def _discover():
        calls.append("discover")

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        types.SimpleNamespace(
            discover_plugins=_discover,
            # main.py now kicks discovery off in a background thread; both
            # entry points count as "discovery work happened in the launcher".
            start_background_plugin_discovery=_discover,
        ),
    )
    # The plain-chat path also arms MCP discovery. Its config probe imports
    # ``hermes_cli.plugins`` (replaced by the stub above), fails, and falls
    # back to "assume configured", which spawned a REAL ``cli-mcp-discovery``
    # daemon thread that was still importing ``tools.mcp.client`` when pytest
    # exited. A daemon thread inside a C-extension import at interpreter
    # finalization dies via pthread_exit → glibc "FATAL: exception not
    # rethrown" → SIGABRT. Plugin discovery is the only subject here.
    monkeypatch.setattr(
        mcp_startup, "start_background_mcp_discovery", lambda **_kw: None
    )
    return calls


def _args(**overrides):
    base = {
        "accept_hooks": False,
        "yolo": False,
        "safe_mode": False,
        "command": None,
        "query": None,
        "image": None,
    }
    base.update(overrides)
    return Namespace(**base)


def test_plugin_discovery_skipped_for_tui_launch(monkeypatch):
    calls = _install_discover_spy(monkeypatch)
    main_mod._prepare_agent_startup(_args(tui=True))
    assert calls == [], (
        "Plugin discovery must not run in the TUI launcher: the spawned "
        "tui_gateway backend discovers plugins itself."
    )


def test_plain_chat_leaves_plugin_discovery_to_the_gateway(monkeypatch):
    # Its turns, plugin commands and pre_command run in the gateway, which loads the plugins (PLG-7).
    calls = _install_discover_spy(monkeypatch)
    main_mod._prepare_agent_startup(_args(tui=False, command="chat"))
    assert calls == []


@pytest.mark.parametrize("command, expected", [
    ({"command": "cron", "cron_command": "run"}, ["discover"]),
    ({"command": "acp"}, []),  # an editor's turns, plugin commands and hooks run in the gateway too
], ids=["cron-run", "acp"])
def test_acp_leaves_plugin_discovery_to_the_gateway_and_cron_run_keeps_it(monkeypatch, command, expected):
    calls = _install_discover_spy(monkeypatch)
    main_mod._prepare_agent_startup(_args(tui=False, **command))
    assert calls == expected
