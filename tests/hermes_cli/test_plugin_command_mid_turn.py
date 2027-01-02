"""Classic CLI: a plugin slash command registered with ``busy_policy="dispatch"`` typed while the
agent runs is dispatched at once, off the UI thread, instead of waiting in ``_pending_input`` for
the turn to end; a command registered without it still waits. Real plugin discovery from a temp
``HERMES_HOME``; the CLI is off the gateway (no session store), so its own registry decides."""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli.gateway_connection import CallStopped
from tests.waiting import wait_until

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
    cli._agent_running, cli.config = True, {}
    ran: list = []
    done = threading.Event()
    cli.process_command = lambda text: (ran.append((text, threading.current_thread().name)), done.set())
    app = SimpleNamespace(current_buffer=SimpleNamespace(reset=lambda **kw: None), invalidate=lambda: None)
    event = SimpleNamespace(app=app)

    assert cli._tui_enter_inline_command(event, "/side-look where is the cap", has_images=False) is True
    assert done.wait(5)
    assert ran == [("/side-look where is the cap", "hermes-plugin-command")]  # never the UI thread
    assert cli._tui_enter_inline_command(event, "/later x", has_images=False) is False  # queued as on main


def test_a_quick_command_shadowing_a_dispatch_plugin_command_waits_for_the_turn(sidecar):
    """Idle dispatch runs the quick command named ``side-look`` (quick_commands precede plugins), so
    mid-turn the quick command owns the name too and is queued, never dispatched beside the turn."""
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli._agent_running = True
    cli.config = {"quick_commands": {"Side-Look": {"type": "exec", "command": "echo quick"}}}
    cli.process_command = lambda text: pytest.fail(f"dispatched mid-turn: {text}")
    event = SimpleNamespace(app=SimpleNamespace(current_buffer=SimpleNamespace(reset=lambda **kw: None),
                                                invalidate=lambda: None))
    assert cli._tui_enter_inline_command(event, "/side-look x", has_images=False) is False


class _CommandConn:
    """The gateway end of ``slash.exec`` (``GatewayConnection.call_until``): the call waits on its wake,
    which the answer sets (``answer``) or Ctrl+C does (then :class:`CallStopped`)."""

    def __init__(self):
        self.events, self.wakes, self.answered = queue.Queue(), {}, set()

    def owned_requests(self, owner):
        return queue.Queue()

    def drop_owned_requests(self, owner):
        pass

    def state(self, session_id):
        return SimpleNamespace(request_listeners=[])

    def call_until(self, method, wake, *, command, **params):
        self.wakes[command] = wake
        wake.wait()
        if command not in self.answered:
            raise CallStopped("stopped")
        return {"type": "exec", "output": command + " done"}

    def answer(self, command):
        self.answered.add(command)
        self.wakes[command].set()


def test_ctrl_c_stops_the_command_still_running_after_an_earlier_one_finished(monkeypatch):
    """Two mid-turn plugin commands, each on its own thread: A starts, B starts, A finishes first. Ctrl+C
    then stops waiting for B (the newest live wait) and never interrupts the turn."""
    from cli import HermesCLI
    from hermes_cli import gateway_plugin_commands
    interrupts: list = []
    monkeypatch.setattr("hermes_cli.cli_tui_mixin.request_hard_interrupt", interrupts.append)
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id, cli._agent_running, cli.agent = "s1", True, object()
    cli._voice_lock, cli._voice_recording, cli._voice_recorder = threading.Lock(), False, None
    cli._slash_confirm_state = cli._model_picker_state = cli._command_palette_state = None
    cli._sudo_state = cli._secret_state = cli._approval_state = cli._clarify_state = cli._connection_state = None
    cli._attached_images, cli._last_ctrl_c_time = [], 0.0
    conn, results = _CommandConn(), {}

    def run(name):
        results[name] = gateway_plugin_commands.call_unbounded(cli, conn, name, name)
    threads = {name: threading.Thread(target=run, args=(name,), daemon=True) for name in ("a", "b")}
    for name in ("a", "b"):
        threads[name].start()
        wait_until(lambda: name in conn.wakes, what=f"/{name} sent")
    conn.answer("a")
    threads["a"].join(5)
    app = SimpleNamespace(current_buffer=SimpleNamespace(text="", reset=lambda **kw: None), invalidate=lambda: None)
    cli._tui_handle_ctrl_c(SimpleNamespace(app=app))
    threads["b"].join(5)
    assert results == {"a": {"type": "exec", "output": "a done"}, "b": gateway_plugin_commands.STOPPED}
    assert interrupts == []  # the turn keeps running
