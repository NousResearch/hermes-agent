"""``hermes sessions new``: open a visible chat and send its first message.

The execution tests drive the real path — parser → ``sessions_new.cmd_new`` → ``gateway_chat`` →
a fake authority peer (or a loopback WebSocket gateway) — so flag propagation, the session label,
the admission wait and the failure exits are judged against the code they run through.
"""

import argparse
import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from hermes_cli import sessions_cmd, sessions_new
from hermes_cli.subcommands.sessions import build_sessions_parser

_PARAMETERS = ["cwd", "model", "reasoning", "yolo", "request_id", "source"]


def _parser():
    parser = argparse.ArgumentParser()
    build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=sessions_cmd.cmd_sessions)
    return parser


def _args(*argv):
    return _parser().parse_args(["sessions", "new", *argv])


def _subparsers(parser):
    return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))


def _new_parser():
    return _subparsers(_subparsers(_parser()).choices["sessions"]).choices["new"]


def _cli_parser():
    """The parser ``hermes`` itself builds: top-level flags, every subcommand."""
    from hermes_cli.main import _build_cli_parser

    parser, _ = _build_cli_parser()
    return parser


def test_sessions_new_dispatch_reaches_the_handler(monkeypatch):
    seen = []
    monkeypatch.setattr(sessions_new, "cmd_new", lambda args: seen.append(args.message) or 0)

    assert sessions_cmd.cmd_sessions(_args("hello")) == 0
    assert seen == [["hello"]]


def test_top_level_flags_before_sessions_new_survive_dispatch(tmp_path):
    """`hermes -m X --reasoning high --yolo --in DIR sessions new …` keeps every value (#28780)."""
    parser = _cli_parser()
    args = parser.parse_args(["-m", "some/model", "--reasoning", "high", "--yolo", "--in", str(tmp_path),
                              "sessions", "new", "hello"])
    assert (args.model, args.reasoning, args.yolo, args.in_dir) == ("some/model", "high", True, str(tmp_path))
    after = parser.parse_args(["sessions", "new", "hello", "-m", "other/model", "--effort", "low"])
    assert (after.model, after.reasoning) == ("other/model", "low")


def test_sessions_new_redeclared_flags_use_suppress():
    """Every `sessions new` flag whose dest also exists at the top level must use SUPPRESS."""
    from hermes_cli._parser import build_top_level_parser

    top, _, _chat = build_top_level_parser()
    top_dests = {a.dest for a in top._actions if a.option_strings and a.dest != "help"}
    offenders = [(a.option_strings, a.dest, a.default) for a in _new_parser()._actions
                 if a.option_strings and a.dest in top_dests and a.default is not argparse.SUPPRESS]
    assert not offenders, offenders


def test_launch_args_carry_the_flags_to_the_gateway_launch(tmp_path):
    args = _args("review", "the", "PRs", "-m", "m-1", "--effort", "high", "--yolo", "--in", str(tmp_path))
    launch = sessions_new.launch_args(args, sessions_new._message(args))
    assert launch.query == "review the PRs" and launch.model == "m-1" and launch.reasoning == "high"
    assert launch.yolo and launch.in_dir == str(tmp_path) and launch.source == "cli"
    assert launch.quiet and launch.oneshot_exit and launch.resume is None and launch.oneshot is None


class _Peer:
    """The authority as the gateway client sees it: records the RPCs and plays one turn."""

    def __init__(self, *, admission="adm-1", parameters=_PARAMETERS, outcome="completed", error=None,
                 sources=("cli", "tool"), reply=None):
        self.calls = []
        self.events = asyncio.Queue()
        self.admission = admission
        self.parameters = parameters
        self.outcome = outcome
        self.error = error
        self.sources = list(sources)
        self.reply = ("hello" if outcome == "completed" else "") if reply is None else reply

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        if method == "runtime.describe":
            return {"session_create": {"sources": self.sources, "parameters": self.parameters}}
        if method == "session.create":
            return {"stored_session_id": "session-123", "info": {"model": params.get("model") or "default"}}
        if method == "prompt.receipt":
            return {"status": "terminal", "result": self.settled()}
        if method == "prompt.submit":
            if self.admission:
                self.events.put_nowait({"method": "event", "params": {
                    "type": "message.complete", "session_id": "session-123", "admission_id": self.admission,
                    "payload": {"text": self.reply, "outcome": self.outcome,
                                "admission_id": self.admission}}})
            return {"admission_id": self.admission} if self.admission else {}
        raise AssertionError(f"unexpected rpc {method}")

    def settled(self):
        result = {"completed": self.outcome == "completed", "failed": self.outcome != "completed",
                  "final_response": self.reply}
        if self.error:
            result["error"] = self.error
        return result

    def method_calls(self, method):
        return [params for name, params in self.calls if name == method]


def _fake_gateway(monkeypatch, peer):
    """Point `sessions new` at *peer*: the chat transport and the launch-provider guard."""
    from hermes_cli import gateway_chat, gateway_chat_startup, gateway_client

    @asynccontextmanager
    async def connected(**_kwargs):
        yield peer

    monkeypatch.setattr(gateway_chat, "connect_gateway", connected)
    monkeypatch.setattr(gateway_client, "connect_gateway", connected)
    monkeypatch.setattr(gateway_chat_startup, "ensure_launch_provider", lambda _args: True)


def test_foreground_prints_the_reply_and_reports_the_session(monkeypatch, capsys):
    peer = _Peer()
    _fake_gateway(monkeypatch, peer)

    assert sessions_new.cmd_new(_args("hello", "-m", "some/model", "--effort", "low", "--yolo")) == 0
    captured = capsys.readouterr()
    assert captured.out == "hello\n" and "Session: session-123" in captured.err
    created = peer.method_calls("session.create")[0]
    assert created["source"] == "cli"  # a visible chat, not the hidden oneshot of `chat -q`
    assert created["model"] == "some/model" and created["reasoning"] == "low" and created["yolo"] is True
    assert peer.method_calls("prompt.submit")[0]["text"] == "hello"


def test_foreground_json_prints_one_object(monkeypatch, capsys):
    _fake_gateway(monkeypatch, _Peer())

    assert sessions_new.cmd_new(_args("hello", "--json")) == 0
    assert json.loads(capsys.readouterr().out) == {
        "session_id": "session-123", "source": "cli", "response": "hello", "exit_code": 0}


def test_foreground_failed_turn_reports_the_error_and_exits_nonzero(monkeypatch, capsys):
    _fake_gateway(monkeypatch, _Peer(outcome="failed", error="provider unavailable"))

    assert sessions_new.cmd_new(_args("hello")) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "Error: provider unavailable" in captured.err


def test_foreground_json_failed_turn_carries_the_error(monkeypatch, capsys):
    _fake_gateway(monkeypatch, _Peer(outcome="failed", error="provider unavailable"))

    assert sessions_new.cmd_new(_args("hello", "--json")) == 1
    assert json.loads(capsys.readouterr().out) == {
        "session_id": "session-123", "source": "cli", "response": "", "exit_code": 1,
        "error": "provider unavailable"}


def test_foreground_partial_reply_keeps_the_failure_on_stderr(monkeypatch, capsys):
    _fake_gateway(monkeypatch, _Peer(outcome="failed", error="provider unavailable", reply="partial answer"))

    assert sessions_new.cmd_new(_args("hello")) == 1
    captured = capsys.readouterr()
    assert captured.out == "partial answer\n" and "Error: provider unavailable" in captured.err


@pytest.mark.parametrize("extra", [(), ("--background",)])
def test_a_refused_model_override_stops_before_the_gateway(monkeypatch, capsys, extra):
    """An explicit -m/--model runs the chat launcher's startup guard: a refusal stops the command."""
    import hermes_cli.main as main_mod

    peer = _Peer()
    _fake_gateway(monkeypatch, peer)

    def refuse(_launch):
        raise SystemExit(1)

    monkeypatch.setattr(main_mod, "_confirm_startup_expensive_model_override", refuse)
    assert sessions_new.cmd_new(_args("hello", "-m", "expensive/model", "--json", *extra)) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "model override refused" and payload["exit_code"] == 1
    assert peer.calls == []


def test_foreground_ctrl_c_exits_130(monkeypatch, capsys):
    class _Interrupting(_Peer):
        async def rpc(self, method, **params):
            if method == "prompt.submit":
                raise KeyboardInterrupt
            return await super().rpc(method, **params)

    _fake_gateway(monkeypatch, _Interrupting())
    assert sessions_new.cmd_new(_args("hello")) == 130
    assert "Detached" in capsys.readouterr().err


def test_foreground_json_ctrl_c_carries_the_interrupted_error(monkeypatch, capsys):
    class _Interrupting(_Peer):
        async def rpc(self, method, **params):
            if method == "prompt.submit":
                raise KeyboardInterrupt
            return await super().rpc(method, **params)

    _fake_gateway(monkeypatch, _Interrupting())
    assert sessions_new.cmd_new(_args("hello", "--json")) == 130
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 130 and payload["error"] == "interrupted"


def test_background_waits_for_the_admission_receipt_and_reports_the_session(monkeypatch, capsys):
    peer = _Peer(admission="adm-7")
    _fake_gateway(monkeypatch, peer)

    assert sessions_new.cmd_new(_args("rebuild the index", "--background", "--json")) == 0
    assert json.loads(capsys.readouterr().out) == {
        "session_id": "session-123", "source": "cli", "background": True}
    assert peer.method_calls("session.create")[0]["source"] == "cli"
    submitted = peer.method_calls("prompt.submit")[0]
    assert submitted["text"] == "rebuild the index" and submitted["finite"] is True


def test_background_fails_when_the_gateway_does_not_admit_the_message(monkeypatch, capsys):
    _fake_gateway(monkeypatch, _Peer(admission=None))

    assert sessions_new.cmd_new(_args("hello", "--background")) == 1
    captured = capsys.readouterr()
    assert "did not admit" in captured.err and captured.out == ""


def test_background_json_prints_an_error_object_when_the_handoff_fails(monkeypatch, capsys):
    peer = _Peer(sources=["cli"])  # the gateway will refuse `--source tool`
    _fake_gateway(monkeypatch, peer)

    assert sessions_new.cmd_new(_args("hello", "--background", "--json", "--source", "tool")) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["background"] is True and payload["exit_code"] == 1 and payload["error"]


def test_background_ctrl_c_exits_130(monkeypatch, capsys):
    class _Interrupting(_Peer):
        async def rpc(self, method, **params):
            if method == "prompt.submit":
                raise KeyboardInterrupt
            return await super().rpc(method, **params)

    _fake_gateway(monkeypatch, _Interrupting())
    assert sessions_new.cmd_new(_args("hello", "--background", "--json")) == 130
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 130 and payload["error"] == "interrupted"


def test_background_refuses_an_oneshot_source(monkeypatch, capsys):
    peer = _Peer()
    _fake_gateway(monkeypatch, peer)

    assert sessions_new.cmd_new(_args("hello", "--background", "--source", "oneshot")) == 2
    assert "oneshot" in capsys.readouterr().err and peer.calls == []


def test_gateway_unavailable_is_reported(monkeypatch, capsys):
    from hermes_cli import gateway_chat, gateway_chat_startup, gateway_client
    from hermes_cli.gateway_client import GatewayClientError

    @asynccontextmanager
    async def down(**_kwargs):
        raise GatewayClientError("Gateway is not running")
        yield  # pragma: no cover

    monkeypatch.setattr(gateway_chat, "connect_gateway", down)
    monkeypatch.setattr(gateway_client, "connect_gateway", down)
    monkeypatch.setattr(gateway_chat_startup, "ensure_launch_provider", lambda _args: True)

    assert sessions_new.cmd_new(_args("hello")) == 1
    assert "Gateway is not running" in capsys.readouterr().err
    assert sessions_new.cmd_new(_args("hello", "--background", "--json")) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "Gateway is not running" and payload["exit_code"] == 1


def test_an_older_gateway_missing_a_creation_option_fails_loudly(monkeypatch, capsys):
    _fake_gateway(monkeypatch, _Peer(parameters=["cwd", "request_id", "source"]))

    assert sessions_new.cmd_new(_args("hello", "-m", "some/model")) == 1
    assert "does not support creation options: model" in capsys.readouterr().err


def test_background_json_reports_an_unconfigured_provider(monkeypatch, capsys):
    from hermes_cli import gateway_chat_startup

    _fake_gateway(monkeypatch, _Peer())
    monkeypatch.setattr(gateway_chat_startup, "ensure_launch_provider", lambda _args: False)

    assert sessions_new.cmd_new(_args("hello", "--background", "--json")) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "credentials or agent init failed" and payload["exit_code"] == 1


def test_desktop_source_is_reported_as_the_gateways_gui_surface(monkeypatch, capsys):
    peer = _Peer(sources=["cli", "gui"])
    _fake_gateway(monkeypatch, peer)

    assert sessions_new.cmd_new(_args("hello", "--source", "desktop", "--json")) == 0
    assert json.loads(capsys.readouterr().out)["source"] == "gui"
    assert peer.method_calls("session.create")[0]["source"] == "gui"


def test_a_message_that_looks_like_a_flag_is_delivered_verbatim(monkeypatch, capsys):
    """No child argv re-parsing: `--profile=other` is the message, not a profile switch."""
    peer = _Peer()
    _fake_gateway(monkeypatch, peer)
    args = _cli_parser().parse_args(["sessions", "new", "--", "--profile=other"])

    assert sessions_new.cmd_new(args) == 0
    assert peer.method_calls("prompt.submit")[0]["text"] == "--profile=other"


def test_unknown_working_directory_is_refused_before_anything_starts(monkeypatch, capsys, tmp_path):
    peer = _Peer()
    _fake_gateway(monkeypatch, peer)

    assert sessions_new.cmd_new(_args("hello", "--in", str(tmp_path / "missing"))) == 2
    assert "no such directory" in capsys.readouterr().err
    assert peer.calls == []


@pytest.mark.parametrize("message", ["   ", "", "\t\n"])
def test_blank_message_is_refused(monkeypatch, capsys, message):
    peer = _Peer()
    _fake_gateway(monkeypatch, peer)
    args = _args("hello")
    args.message = [message]

    assert sessions_new.cmd_new(args) == 2
    assert "message" in capsys.readouterr().err and peer.calls == []


@pytest.mark.asyncio
async def test_sessions_new_runs_against_a_loopback_gateway(monkeypatch, capsys):
    """The real transport: a WebSocket gateway on 127.0.0.1:0 answers the three RPCs of one turn."""
    from websockets.asyncio.server import serve

    calls = []

    async def describe(_ws, _params):
        return {"result": {"session_create": {"sources": ["cli"], "parameters": _PARAMETERS}}}

    async def create(_ws, params):
        return {"result": {"stored_session_id": "local-ws-1", "info": {"model": params.get("model")}}}

    async def submit(ws, _params):
        await ws.send(json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "type": "message.complete", "session_id": "local-ws-1", "admission_id": "adm-ws",
            "payload": {"text": "hola", "outcome": "completed", "admission_id": "adm-ws"}}}))
        return {"result": {"admission_id": "adm-ws"}}

    async def receipt(_ws, _params):
        return {"result": {"status": "terminal", "result": {"completed": True, "final_response": "hola"}}}

    handlers = {"runtime.describe": describe, "session.create": create,
                "prompt.submit": submit, "prompt.receipt": receipt}

    async def peer(ws):
        async for raw in ws:
            request = json.loads(raw)
            method, params = request["method"], request.get("params") or {}
            calls.append((method, params))
            handler = handlers.get(method)
            reply = await handler(ws, params) if handler else {
                "error": {"code": -32601, "message": f"unexpected method {method}"}}
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": request["id"], **reply}))

    async with serve(peer, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("HERMES_TUI_GATEWAY_URL", f"ws://127.0.0.1:{port}")
        args = _args("hola", "--json")
        code = await asyncio.to_thread(sessions_new.cmd_new, args)

    assert code == 0
    assert json.loads(capsys.readouterr().out) == {
        "session_id": "local-ws-1", "source": "cli", "response": "hola", "exit_code": 0}
    assert [name for name, _ in calls] == ["runtime.describe", "session.create", "prompt.submit",
                                           "prompt.receipt"]
    assert calls[1][1]["source"] == "cli" and calls[2][1]["text"] == "hola"
