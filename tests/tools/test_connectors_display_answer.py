"""``tools.connectors.display.apply_answer`` handles a malformed card answer like the other card
answers do (catalog / mcp): leave the operation unsettled instead of leaking JSONDecodeError.

Also covers the first-winner boundary of a display card's ``said``: a losing answer that was already
dispatched must not overwrite the text frozen by the winning settlement.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import ExitStack, suppress
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.fixtures.storage_seed import seed_session
from tools.connectors import display as display_module
from tools.connectors import live
from tools.connectors.contract import SettleReason
from tools.connectors.display import DisplayOperation, apply_answer, run_display

SID = "display-answer-session"
ROUTE = "display-answer-route"


@pytest.fixture(autouse=True)
def _clean_live():
    live._open.clear()
    yield
    live._open.clear()


def _operation() -> DisplayOperation:
    return DisplayOperation([], session_key="s", tool_call_id="t", suggested=["gmail"])


def test_valid_said_settles_with_continue() -> None:
    operation = _operation()
    apply_answer(operation, json.dumps({"said": "  connect gmail  "}))
    assert operation.said == "connect gmail"
    assert operation.settled_by == SettleReason.continue_


def test_continue_without_said_settles() -> None:
    operation = _operation()
    apply_answer(operation, json.dumps({"settled_by": SettleReason.continue_.value}))
    assert operation.said is None
    assert operation.settled_by == SettleReason.continue_


def test_empty_answer_is_ignored() -> None:
    operation = _operation()
    apply_answer(operation, "{}")
    assert operation.said is None
    assert not operation.settled


def test_malformed_json_leaves_operation_unsettled() -> None:
    operation = _operation()
    apply_answer(operation, "{bad")
    assert operation.said is None
    assert not operation.settled


def test_non_object_json_leaves_operation_unsettled() -> None:
    for raw in ("[1, 2]", '"said"', "null", "3"):
        operation = _operation()
        apply_answer(operation, raw)
        assert operation.said is None
        assert not operation.settled


@pytest.mark.parametrize("raw_said", [123, True, ["gmail"], {"text": "gmail"}])
def test_non_string_said_is_not_coerced_into_text(raw_said) -> None:
    operation = _operation()
    apply_answer(operation, json.dumps({"said": raw_said}))
    assert operation.said is None
    assert not operation.settled

    operation2 = _operation()
    apply_answer(operation2, json.dumps({"said": raw_said, "settled_by": "continue"}))
    assert operation2.settled_by == SettleReason.continue_
    assert operation2.said is None


def test_losing_answer_after_settlement_never_changes_said() -> None:
    operation = _operation()
    apply_answer(operation, json.dumps({"said": "first text"}))
    apply_answer(operation, json.dumps({"said": "late text"}))
    assert operation.said == "first text"

    deadline_op = _operation()
    deadline_op.settle(SettleReason.deadline)
    apply_answer(deadline_op, json.dumps({"said": "late text"}))
    assert deadline_op.said is None
    assert deadline_op.settled_by == SettleReason.deadline


# --- Real session-authority interleaving harness (isolated SQLite, real owner handler, real run_display) ---


def _make_authority(tmp_path):
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_contract import SessionActor
    from hermes_constants import get_hermes_home

    store = storage_handle(tmp_path)
    seed_session(store, SID, "telegram")
    epoch = store.runtime.begin_epoch(instance_id="display-answer-test")
    # Match live.open's process-home key when live.get resolves authority.profile_id.
    profile_id = str(get_hermes_home())
    authority = SessionAuthority(
        SimpleNamespace(), profile_id=profile_id, instance_id="display-answer-test",
        epoch=epoch, persistence=store,
    )
    authority.sessions[SID] = LiveSession(None, ROUTE)
    actor = SessionActor("owner", profile_id, frozenset({"session:control", "session:read"}), "t1")
    conn = SimpleNamespace(authority=authority, actor=actor)
    return authority, conn


def _respond_params(operation, result):
    return {
        "owner": {"type": "session", "session_id": SID},
        "op_id": operation.op_id,
        "result": result,
    }


@pytest.mark.parametrize("winner_kind", ["first_text", "continue", "deadline"])
def test_competing_responses_keep_winning_settlement_said_seq_and_reason(tmp_path, monkeypatch, winner_kind):
    from gateway.session_connections import handlers as connection_handlers

    authority, conn = _make_authority(tmp_path)
    handler = connection_handlers(conn)["connection.respond"]

    real_apply = display_module.apply_answer
    late_entered = threading.Event()
    late_release = threading.Event()

    def guarded_apply(op, raw):
        # Hold an already-validated, already-dispatched late answer right before it folds into the card.
        if '"late text"' in raw:
            late_entered.set()
            assert late_release.wait(10), "late response was never released"
        return real_apply(op, raw)

    monkeypatch.setattr(display_module, "apply_answer", guarded_apply)

    class HoldingClient:
        """Deterministic account client: the second list call (result hook) waits on the test."""

        def __init__(self):
            self.calls = 0
            self.lock = threading.Lock()
            self.in_result = threading.Event()
            self.finish_result = threading.Event()

        def list_connectors(self):
            with self.lock:
                self.calls += 1
                n = self.calls
            if n >= 2:
                self.in_result.set()
                assert self.finish_result.wait(10), "result projection was never released"
            return [{"connector": "gmail", "connected": True}]

    client = HoldingClient()
    tool_results: list[str] = []
    tool_thread = threading.Thread(
        target=lambda: tool_results.append(run_display(
            client, ["gmail"], session_key=ROUTE, tool_call_id="tc-1", connection_callback=lambda _p: None,
        )),
        daemon=True,
    )

    async def _run() -> None:
        tool_thread.start()
        deadline = time.monotonic() + 5
        operation = live.current(ROUTE, profile_home=authority.profile_id)
        while operation is None and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
            operation = live.current(ROUTE, profile_home=authority.profile_id)
        assert operation is not None, "run_display operation did not open"
        try:
            late_params = _respond_params(operation, {"said": "late text"})
            late_task = asyncio.create_task(handler(None, late_params))
            assert await asyncio.to_thread(late_entered.wait, 5), "late worker never started"

            if winner_kind == "first_text":
                winner_out = await handler(None, _respond_params(operation, {"said": "first text"}))
                expected_said, expected_reason = "first text", SettleReason.continue_
            elif winner_kind == "continue":
                winner_out = await handler(None, _respond_params(operation, {"settled_by": "continue"}))
                expected_said, expected_reason = None, SettleReason.continue_
            else:
                # Let the real drive_operation deadline watcher win while the late worker is held.
                winner_out = {"status": "ok", "settled": True}
                operation.deadline_at = time.time() + 0.05
                operation.wake.set()
                deadline = time.monotonic() + 5
                while not operation.settled and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                expected_said, expected_reason = None, SettleReason.deadline

            assert winner_out == {"status": "ok", "settled": True}
            assert operation.settled and operation.settled_by == expected_reason
            frozen = operation.snapshot()

            # Result hook starts (2nd account-list call) before the losing response lands.
            assert await asyncio.to_thread(client.in_result.wait, 5), "result hook never reached account list"
            late_release.set()
            late_reply = await asyncio.wait_for(late_task, timeout=5)
            assert late_reply == {"status": "ok", "settled": True}

            after_late = operation.snapshot()
            assert after_late["seq"] == frozen["seq"]
            assert after_late["settled_at"] == frozen["settled_at"]
            assert after_late["settled_by"] == frozen["settled_by"]
            assert operation.said == expected_said

            client.finish_result.set()
            await asyncio.to_thread(tool_thread.join, 5)
            assert not tool_thread.is_alive()
            payload = json.loads(tool_results[0])
            assert payload.get("said") == expected_said
            if expected_said is None:
                assert "said" not in payload
            if winner_kind == "deadline":
                assert payload.get("timed_out") is True
            assert operation.snapshot()["seq"] == frozen["seq"]
        finally:
            late_release.set()
            client.finish_result.set()

    try:
        asyncio.run(_run())
    finally:
        late_release.set()
        client.finish_result.set()
        if tool_thread.is_alive():
            tool_thread.join(timeout=5)


@pytest.mark.parametrize("bad_result", [
    "not-an-object",
    None,
    7,
    {"said": 123},
    {"said": ["gmail"]},
    {"said": {"text": "gmail"}},
    {"said": "ok", "unknown_field": 1},
])
def test_session_authority_public_ingress_refuses_invalid_answers(tmp_path, bad_result):
    from gateway.session_connections import ConnectorRefusal
    from gateway.session_connections import handlers as connection_handlers
    from tui_gateway.connector_refusals import INVALID_ANSWER

    _authority, conn = _make_authority(tmp_path)
    handler = connection_handlers(conn)["connection.respond"]
    operation = DisplayOperation([], session_key=ROUTE, tool_call_id="t", suggested=["gmail"])
    live.open(operation)
    seq_before = operation.snapshot()["seq"]

    with pytest.raises(ConnectorRefusal) as exc_info:
        asyncio.run(handler(None, _respond_params(operation, bad_result)))
    assert exc_info.value.wire_code == INVALID_ANSWER[0] == 4002
    assert not operation.settled and operation.said is None
    assert operation.snapshot()["seq"] == seq_before


class _PipeClient:
    """JSON-RPC pipe client over the real legacy stdio dispatch (mirrors tui_gateway RPC tests)."""

    def __init__(self, stack):
        from tui_gateway.transport import StdioTransport

        read_fd, write_fd = os.pipe()
        self.reader = stack.enter_context(os.fdopen(read_fd, "r", encoding="utf-8"))
        self.writer = os.fdopen(write_fd, "w", encoding="utf-8")
        stack.callback(lambda: suppress(BrokenPipeError) and self.writer.close())
        self.transport = StdioTransport(lambda: self.writer, threading.Lock())
        self.frames: list[dict] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.reader:
            self.frames.append(json.loads(line))

    def call(self, method, **params):
        from tui_gateway import server

        before = len(self.frames)
        response = server.dispatch(
            {"jsonrpc": "2.0", "id": 7, "method": method,
             "params": {"owner": {"type": "session", "session_id": SID}, **params}},
            self.transport,
        )
        if response is not None:
            return response
        deadline = time.time() + 3
        while time.time() < deadline:
            replies = [f for f in list(self.frames)[before:] if f.get("id") == 7]
            if replies:
                return replies[-1]
            time.sleep(0.01)
        raise AssertionError("no JSON-RPC reply from legacy stdio dispatch")


def test_legacy_stdio_public_ingress_refuses_invalid_answers(monkeypatch):
    from tui_gateway import server

    with ExitStack() as stack:
        client = _PipeClient(stack)
        session = dict(
            transport=client.transport, agent=None, session_key=SID, history=[],
            history_lock=threading.Lock(), history_version=0, running=False, attached_images=[],
            source="desktop",
        )
        monkeypatch.setitem(server._sessions, SID, session)
        operation = DisplayOperation([], session_key=SID, tool_call_id="t", suggested=["gmail"])
        live.open(operation)
        seq_before = operation.snapshot()["seq"]

        invalid_results = ["not-an-object", None, 7, {"said": 123}, {"said": ["gmail"]}, {"said": {"x": 1}}]
        for bad in invalid_results:
            reply = client.call("connection.respond", op_id=operation.op_id, result=bad)
            assert reply["error"]["code"] == 4002, (bad, reply)
            assert not operation.settled and operation.said is None
            assert operation.snapshot()["seq"] == seq_before

        # Unknown field is refused even earlier by the legacy method envelope contract (4000).
        unknown = client.call(
            "connection.respond", op_id=operation.op_id, result={"said": "ok", "unknown_field": 1}
        )
        assert unknown["error"]["code"] == 4000, unknown
        assert not operation.settled and operation.said is None
