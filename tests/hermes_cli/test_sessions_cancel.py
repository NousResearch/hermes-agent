"""`hermes sessions cancel`: stop a session's live turn by ID or title without attaching to it (#169745)."""
import argparse
import asyncio
import json

import pytest

SESSION = "local-abc"
LIVE = "admission-live"
QUEUED = "admission-queued"


def _error(reason):
    return {"error": {"code": 4001, "message": reason, "data": {"reason": reason}}}


def _snapshot(*rows):
    return {"session_id": SESSION, "stored_session_id": SESSION, "pending": list(rows)}


LIVE_ROW = {"admission_id": LIVE, "status": "started", "execution_generation": 7, "text": "refactor everything"}
QUEUED_ROW = {"admission_id": QUEUED, "status": "queued", "execution_generation": None, "text": "then run tests"}
# A queued row in transfer to the running turn reads started, but is not a turn of its own.
STEERING_ROW = {"admission_id": "admission-steer", "status": "started", "execution_generation": 7,
                "steering": True, "text": "also check docs"}
# A turn lost in a crash belongs to `sessions discard`, never to cancel.
UNKNOWN_ROW = {"admission_id": "admission-lost", "status": "unknown", "execution_generation": 3}


class FakeOwner:
    """A websocket owner that records every RPC and answers from small per-method scripts."""

    def __init__(self, snapshot, *, receipts=(), cancel=None):
        self.snapshot = snapshot
        self.receipts = list(receipts)  # prompt.receipt answers in order; the last one repeats
        self.cancel = cancel or (lambda params: {"result": {"status": "started"}})
        self.calls = []

    def answer(self, method, params):
        if method == "session.resume":
            return _error("not_found") if "session_id" in params else {"result": self.snapshot}
        if method == "prompt.cancel":
            return self.cancel(params)
        if method == "prompt.receipt":
            return {"result": self.receipts.pop(0) if len(self.receipts) > 1 else self.receipts[0]}
        if method == "session.interrupt":
            return {"result": {"status": "interrupting"}}
        return _error("unsupported")

    async def __call__(self, ws):
        async for raw in ws:
            request = json.loads(raw)
            self.calls.append((request["method"], request["params"]))
            reply = self.answer(request["method"], request["params"])
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": request["id"], **reply}))


async def _run(monkeypatch, owner, *argv, tty=False):
    from websockets.asyncio.server import serve

    from hermes_cli import sessions_cmd, sessions_cancel
    from hermes_cli.subcommands.sessions import build_sessions_parser

    parser = argparse.ArgumentParser()
    build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=sessions_cmd.cmd_sessions)
    monkeypatch.setattr("sys.stdin.isatty", lambda: tty)
    monkeypatch.setattr(sessions_cancel, "_POLL_S", 0.01)
    async with serve(owner, "127.0.0.1", 0) as server:
        monkeypatch.setenv("HERMES_TUI_GATEWAY_URL", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        args = parser.parse_args(["sessions", "cancel", "my long session", *argv])
        return await asyncio.to_thread(args.func, args)


def _methods(owner):
    return [method for method, _ in owner.calls]


@pytest.mark.asyncio
async def test_cancel_stops_the_started_admission_and_waits_for_its_receipt_to_settle(monkeypatch, capsys):
    """Resolved by title like `--resume`; only the running turn is cancelled (never the steering row,
    the lost row or the queued input behind it), and the command returns once the receipt is terminal."""
    owner = FakeOwner(_snapshot(UNKNOWN_ROW, LIVE_ROW, STEERING_ROW, QUEUED_ROW), receipts=[
        {"status": "started"}, {"status": "started"}, {"status": "terminal", "outcome": "interrupted"}])

    assert await _run(monkeypatch, owner, "--yes") == 0

    assert owner.calls[:3] == [
        ("session.resume", {"session_id": "my long session"}),
        ("session.resume", {"title": "my long session"}),
        ("prompt.cancel", {"session_id": SESSION, "admission_id": LIVE}),
    ]
    assert set(_methods(owner)[3:]) == {"prompt.receipt"}
    assert all(params == {"session_id": SESSION, "admission_id": LIVE} for _, params in owner.calls[3:])
    assert capsys.readouterr().out.strip() == f"Stopped {LIVE} (interrupted)"


@pytest.mark.asyncio
async def test_queued_withdraws_queued_input_before_stopping_the_turn(monkeypatch, capsys):
    """Withdrawn first, so the owner's drain cannot claim the next row once the turn stops."""
    owner = FakeOwner(_snapshot(LIVE_ROW, QUEUED_ROW), receipts=[{"status": "terminal", "outcome": "interrupted"}],
                      cancel=lambda params: {"result": {"status": "terminal", "outcome": "cancelled"}
                                             if params["admission_id"] == QUEUED else {"status": "started"}})

    assert await _run(monkeypatch, owner, "--queued", "--yes") == 0

    cancels = [params["admission_id"] for method, params in owner.calls if method == "prompt.cancel"]
    assert cancels == [QUEUED, LIVE]
    assert capsys.readouterr().out.split("\n")[:2] == [f"Withdrew queued {QUEUED}", f"Stopped {LIVE} (interrupted)"]


@pytest.mark.asyncio
async def test_nothing_running_exits_1_without_cancelling(monkeypatch, capsys):
    owner = FakeOwner(_snapshot(QUEUED_ROW, UNKNOWN_ROW, STEERING_ROW))

    assert await _run(monkeypatch, owner, "--yes") == 1

    assert _methods(owner) == ["session.resume", "session.resume"]
    assert f"Nothing to cancel: session {SESSION} has no running turn." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_without_yes_a_non_tty_stdin_is_refused_and_nothing_is_cancelled(monkeypatch, capsys):
    owner = FakeOwner(_snapshot(LIVE_ROW))

    assert await _run(monkeypatch, owner) == 2

    assert "prompt.cancel" not in _methods(owner)
    assert "--yes" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_interactive_confirmation_lists_the_turn_and_a_no_cancels_nothing(monkeypatch, capsys):
    owner = FakeOwner(_snapshot(LIVE_ROW, QUEUED_ROW))
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    assert await _run(monkeypatch, owner, "--queued", tty=True) == 1

    out = capsys.readouterr().out
    assert f"running  {LIVE}  refactor everything" in out
    assert f"queued   {QUEUED}  then run tests  (withdrawn)" in out
    assert "prompt.cancel" not in _methods(owner)


@pytest.mark.asyncio
async def test_a_turn_that_does_not_end_within_the_timeout_exits_3(monkeypatch, capsys):
    owner = FakeOwner(_snapshot(LIVE_ROW), receipts=[{"status": "started"}])

    assert await _run(monkeypatch, owner, "--yes", "--timeout", "0.05", "--json") == 3

    report = json.loads(capsys.readouterr().out)
    assert report == {"session_id": SESSION, "stopped": [], "withdrawn": [], "unsettled": [{"admission_id": LIVE}]}


@pytest.mark.asyncio
async def test_stale_generation_interrupts_the_generation_the_admissions_own_receipt_names(monkeypatch, capsys):
    """The claim moved under the snapshot: interrupt the receipt's generation, never a guessed one."""
    owner = FakeOwner(_snapshot(LIVE_ROW), cancel=lambda params: _error("stale_generation"), receipts=[
        {"status": "started", "execution_generation": 9}, {"status": "terminal", "outcome": "interrupted"}])

    assert await _run(monkeypatch, owner, "--yes", "--json") == 0

    assert ("session.interrupt", {"session_id": SESSION, "execution_generation": 9}) in owner.calls
    report = json.loads(capsys.readouterr().out)
    assert report["stopped"] == [{"admission_id": LIVE, "outcome": "interrupted"}]


@pytest.mark.asyncio
async def test_permission_denied_is_reported_with_exit_1(monkeypatch, capsys):
    owner = FakeOwner(_snapshot(LIVE_ROW), cancel=lambda params: _error("permission_denied"))

    assert await _run(monkeypatch, owner, "--yes") == 1

    assert "permission_denied" in capsys.readouterr().err


def test_timeout_must_be_positive():
    from hermes_cli import sessions_cmd
    from hermes_cli.subcommands.sessions import build_sessions_parser

    parser = argparse.ArgumentParser()
    build_sessions_parser(parser.add_subparsers(dest="command"), cmd_sessions=sessions_cmd.cmd_sessions)
    with pytest.raises(SystemExit):
        parser.parse_args(["sessions", "cancel", "s", "--timeout", "0"])
