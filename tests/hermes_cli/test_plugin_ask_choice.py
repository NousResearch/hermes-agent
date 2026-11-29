"""A plugin slash command asks the classic CLI's user to pick an option (``ctx.ask_choice``) with the
CLI's own clarify panel, and gets the picked choice's value back:

* in process (no gateway), the handler's ``ask_choice`` opens the panel directly;
* on the gateway, the handler runs there and asks with a ``clarify`` server request; the CLI answers
  it with the same panel while it still waits for its ``slash.exec`` reply.
"""
from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
import types
from pathlib import Path

import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli.gateway_connection import GatewayConnection
from hermes_cli.plugins import PluginManager

_CHOICES = [{"value": "default", "label": "Default", "description": "delegation.model / parent model"},
            {"value": "model_map", "label": "Model routes"}, "profile_routes"]
_LABELS = ["Default — delegation.model / parent model", "Model routes", "profile_routes"]


def _panel(pick):
    """The CLI's clarify panel answering with the label at index *pick*; records what it showed."""
    shown = []

    def clarify_callback(questions):
        shown.append(questions)
        return {"answers": {questions[0]["qid"]: questions[0]["choices"][pick]}, "outcome": "submitted"}
    return clarify_callback, shown


@pytest.fixture
def plugin_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    plugin = home / "plugins" / "pick"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(json.dumps({"name": "pick", "version": "0.1.0"}), encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "def register(ctx):\n"
        f"    choices = {_CHOICES!r}\n"
        "    ctx.register_command('delegation', lambda arg: 'MODE=%s' % ctx.ask_choice('Delegation mode', choices))\n")
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["pick"]}}), encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: tmp_path / "empty-bundled")
    monkeypatch.setattr(PluginManager, "_scan_entry_points", lambda self: [])
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins()
    yield home
    plugins_mod._reset_plugin_managers_for_tests()


def test_an_in_process_plugin_command_picks_with_the_cli_clarify_panel(plugin_home, monkeypatch, capsys):
    from cli import HermesCLI
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command
    monkeypatch.setattr("hermes_cli.gateway_side.connection_for", lambda _cli: None)
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "s1"
    cli._clarify_callback, shown = _panel(1)
    cli._run_plugin_slash_command("/delegation", "")
    assert "MODE=model_map" in capsys.readouterr().out
    assert shown == [[{"qid": "q0", "question": "Delegation mode", "choices": _LABELS, "multi_select": False}]]
    # Called where no surface binds an asker (a hook, a cron job): None, and the handler says so itself.
    assert invoke_plugin_command(plugins_mod.get_plugin_command_handler("delegation"), "") == "MODE=None"


class _Feed:
    """A gateway socket's frames, read by the connection's real ``_pump`` until they run out."""

    def __init__(self, frames):
        self.frames = list(frames)

    async def get(self):
        if not self.frames:
            raise asyncio.CancelledError
        return self.frames.pop(0)


def _ask(request_id, session_id, question, choices, owner=None):
    """A ``clarify`` server request as the gateway sends it; a plugin command's carries its ``owner``."""
    return {"jsonrpc": "2.0", "id": request_id, "method": "clarify", "params": {
        "session_id": session_id, **({"owner": owner} if owner else {}),
        "questions": [{"qid": "q0", "question": question, "choices": choices, "multi_select": False}]}}


class _GatewayConnection(GatewayConnection):
    """The CLI's real gateway connection (its frame routing) with the gateway faked: the command's handler
    asks with a ``clarify`` server request on the session's stream, and its reply waits for the answer."""

    def __init__(self, session_id):
        super().__init__()
        self.session_id = session_id
        self.answers: queue.Queue = queue.Queue()

    def ingest(self, *frames):
        async def pump():
            try:
                await self._pump(types.SimpleNamespace(events=_Feed(frames)))
            except asyncio.CancelledError:
                pass
        asyncio.run(pump())

    def call_until(self, method, wake, **params):
        assert (method, params["command"]) == ("slash.exec", "delegation")
        self.ingest({"jsonrpc": "2.0", "method": "event", "params": {
            "session_id": self.session_id, "type": "message.delta", "payload": {"text": "later turn"}}},
            _ask("srq-1", self.session_id, "Delegation mode", _LABELS, params.get("ask_owner")))
        request_id, result = self.answers.get(timeout=10)
        assert request_id == "srq-1"
        return {"type": "exec", "output": "MODE=" + result["answers"]["q0"]}

    def reply(self, request_id, result):
        self.answers.put((request_id, result))
        return True


def test_a_gateway_plugin_command_choice_is_answered_while_the_cli_waits(monkeypatch, capsys):
    from cli import HermesCLI
    from hermes_cli import gateway_plugin_commands
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "s1"
    cli._clarify_callback, shown = _panel(2)
    connection = _GatewayConnection("s1")
    monkeypatch.setattr("hermes_cli.gateway_side.connection_for", lambda _cli: connection)
    result: list = []
    runner = threading.Thread(target=lambda: result.append(gateway_plugin_commands.run(cli, "delegation", "")))
    runner.start()
    runner.join(15)
    assert result == [True]
    assert "MODE=profile_routes" in capsys.readouterr().out
    assert shown and shown[0][0]["choices"] == _LABELS
    # The session's other frames stay queued, in order, for the turn pump that owns them.
    assert [f["params"]["type"] for f in list(connection.events.queue)] == ["message.delta"]


def test_a_settled_choice_closes_the_cli_picker(monkeypatch, capsys):
    """Another viewer answers the command's picker (the gateway's ``request.cancel``): the CLI's panel closes
    instead of keeping the input for an already-settled request."""
    from cli import HermesCLI
    from hermes_cli import gateway_plugin_commands
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "s1"
    opened, closed = threading.Event(), threading.Event()

    def panel(questions):
        opened.set()
        closed.wait(10)  # a withdrawn panel returns nothing
    cli._clarify_callback = panel
    cli._withdraw_gateway_modal = lambda method, owner=None: closed.set() if method == "clarify" else None
    connection = _GatewayConnection("s1")

    def other_viewer_answers(method, wake, **params):
        connection.ingest(_ask("srq-1", "s1", "Delegation mode", _LABELS, params.get("ask_owner")))
        assert opened.wait(10)
        for listener in list(connection.state("s1").request_listeners):
            listener({"id": "srq-1", "method": "clarify"})
        connection.answers.get(timeout=10)  # the panel's late reply, dropped by the gateway
        return {"type": "exec", "output": "MODE=model_map"}
    connection.call_until = other_viewer_answers
    monkeypatch.setattr("hermes_cli.gateway_side.connection_for", lambda _cli: connection)
    result: list = []
    runner = threading.Thread(target=lambda: result.append(gateway_plugin_commands.run(cli, "delegation", "")))
    runner.start()
    runner.join(15)
    assert closed.is_set() and result == [True]
    assert "MODE=model_map" in capsys.readouterr().out


def test_a_described_choice_still_accepts_its_plain_label():
    from hermes_cli.plugin_choices import ask_choice, bind_asker
    with bind_asker(lambda question, labels: "model routes"):
        assert ask_choice("Delegation mode", [
            {"value": "model_map", "label": "Model routes", "description": "a model per task"}]) == "model_map"


def test_a_mid_turn_command_ask_and_the_turn_clarify_each_reach_their_own_asker(monkeypatch):
    """Live repro (#161398): ``/sidecheck`` asks while the turn runs, then the turn's clarify tool asks. The
    turn's pump takes the session's frames as they come, and the command's waiter must not take the turn's:
    answering the command's question returns it to the command, and the turn's panel shows next and gets
    its own answer, never withdrawn as cancelled when the command finishes."""
    from unittest.mock import MagicMock
    from cli import HermesCLI
    from hermes_cli import gateway_plugin_commands
    from hermes_cli.cli_modal_mixin import ClarifyLine
    from hermes_cli.gateway_agent import GatewayAgent
    monkeypatch.setattr("tools.clarify_gateway.resolve_clarify_timeout", lambda *_a, **_k: 60)
    # The turn's pump blocks on the queue while the command's waiter polls it: the pump reads a new frame
    # first, as it did live. A slow poll makes that order certain.
    monkeypatch.setattr(gateway_plugin_commands, "_CHOICE_POLL_S", 0.5)
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id, cli._agent_running, cli._clarify_line = "s1", True, ClarifyLine()
    cli._clarify_state, cli._clarify_freetext, cli._clarify_multi_base = None, False, None
    cli._clarify_prefill, cli._clarify_deadline = "", None
    cli._paint_now = cli._persist_prompt_summary = MagicMock()
    connection = _GatewayConnection("s1")
    replies: dict = {}
    connection.reply = lambda request_id, result: replies.setdefault(request_id, result) or True
    monkeypatch.setattr("hermes_cli.gateway_side.connection_for", lambda _cli: connection)

    def wait_for(predicate):
        deadline = time.time() + 5
        while not predicate() and time.time() < deadline:
            time.sleep(0.01)
        assert predicate()

    def shown():
        return (cli._clarify_state or {}).get("question")

    def answer(choice):
        cli._clarify_state["selected"] = cli._clarify_state["choices"].index(choice)
        cli._clarify_batch_enter(cli._clarify_state)

    def slash_exec(method, wake, **params):  # the gateway runs /sidecheck: its handler's ask_choice
        connection.ingest(_ask("srq-side", "s1", "SIDE_Q", ["red", "blue"], params.get("ask_owner")))
        wait_for(lambda: "srq-side" in replies and shown() == "MAIN_Q")  # live: it returned with MAIN_Q up
        return {"type": "exec", "output": "ask_answer=" + replies["srq-side"]["answers"]["q0"]}
    connection.call_until = slash_exec

    turn_done = threading.Event()
    turn = GatewayAgent.__new__(GatewayAgent)
    turn.connection, turn.clarify_callback, turn._open_request = connection, cli._clarify_callback, None

    def turn_pump():  # GatewayAgent._pump's server-request leg: the session's frames, first come
        while not turn_done.is_set():
            try:
                frame = connection.events.get(timeout=0.05)
            except queue.Empty:
                continue
            if isinstance(frame, dict) and frame.get("method") == "clarify" and "id" in frame:
                turn._answer_request(frame)
    pump = threading.Thread(target=turn_pump, daemon=True)
    pump.start()
    command = threading.Thread(target=gateway_plugin_commands.run, args=(cli, "sidecheck", "ask"), daemon=True)
    command.start()
    wait_for(lambda: shown() == "SIDE_Q")
    connection.ingest(_ask("srq-main", "s1", "MAIN_Q", ["x", "y"]))  # the turn's clarify tool, still waiting
    wait_for(lambda: len(cli._clarify_line._line) == 2)
    answer("blue")
    command.join(5)
    wait_for(lambda: shown() == "MAIN_Q")
    answer("y")
    wait_for(lambda: "srq-main" in replies)
    turn_done.set()
    assert replies["srq-side"] == {"answers": {"q0": "blue"}, "outcome": "submitted"}
    assert replies["srq-main"] == {"answers": {"q0": "y"}, "outcome": "submitted"}
