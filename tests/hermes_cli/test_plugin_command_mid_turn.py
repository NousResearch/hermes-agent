"""Classic CLI: a plugin slash command registered with ``busy_policy="dispatch"`` typed while the
agent runs is dispatched at once, off the UI thread, instead of waiting in ``_pending_input`` for
the turn to end; a command registered without it still waits. Real plugin discovery from a temp
``HERMES_HOME``; the CLI is off the gateway (no session store), so its own registry decides."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

import hermes_cli.plugins as plugins_mod

_BODY = (
    "def register(ctx):\n"
    "    ctx.register_command('side-look', lambda raw: raw, description='d', busy_policy='dispatch')\n"
    "    ctx.register_command('later', lambda raw: raw, description='d')\n"
)


@pytest.fixture
def sidecar(monkeypatch):
    plugin_dir = Path(os.environ["HERMES_HOME"]) / "plugins" / "sidecar"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "sidecar"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_BODY, encoding="utf-8")
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["sidecar"]}}), encoding="utf-8")
    monkeypatch.setattr(plugins_mod, "_plugin_manager", plugins_mod.PluginManager())
    plugins_mod.discover_plugins(force=True)


def test_busy_enter_dispatches_only_the_opted_in_plugin_command_beside_the_turn(sidecar):
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli._agent_running = True
    ran: list = []
    done = threading.Event()
    cli.process_command = lambda text: (ran.append((text, threading.current_thread().name)), done.set())
    app = SimpleNamespace(current_buffer=SimpleNamespace(reset=lambda **kw: None), invalidate=lambda: None)
    event = SimpleNamespace(app=app)

    assert cli._tui_enter_inline_command(event, "/side-look where is the cap", has_images=False) is True
    assert done.wait(5)
    assert ran == [("/side-look where is the cap", "hermes-plugin-command")]  # never the UI thread
    assert cli._tui_enter_inline_command(event, "/later x", has_images=False) is False  # queued as on main
