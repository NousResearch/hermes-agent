"""A prompt the owner ran in one turn with a notice ahead of it (``gateway.session_queue_batch``).

The turn's frames name only the batch's head, the notice. The terminal waiting for its own prompt must
still show the reply and end the turn, through the real merge, completion payload and client pump.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway import session_queue_batch
from gateway.config import Platform
from gateway.session_automation import admission_display
from gateway.session_settlement_recovery import completion_payload
from hermes_cli.gateway_agent import GatewayAgent
from tests.hermes_cli.test_gateway_agent import SID, frame
from tests.hermes_cli.test_gateway_tools_notify import _connected, _idle_cli, _play

NOTICE = {"seq": 1, "admission_id": "adm-notice", "request_id": "n", "principal_id": "automation:x",
          "status": "queued", "intent": "queue", "payload": {
              "text": "[ASYNC DELEGATION BATCH COMPLETE]", "local_automation_v1": {
                  "identity": '["async_delegation","d",""]', "display_kind": "async_delegation_complete",
                  "display_text": "Delegation finished"}}}
PROMPT = {"seq": 2, "admission_id": "adm-user", "request_id": "u", "principal_id": "sid", "status": "queued",
          "intent": "queue", "payload": {"text": "my ask", "surface_v1": {"surface": "cli"}}}


def _merged_turn(monkeypatch, rows, generation):
    """The frames the owner publishes for ``rows`` claimed together: start, reply text, completion."""
    async def valid(*_args, **_kw):
        return None
    monkeypatch.setattr(session_queue_batch, "_validate", valid)
    live = SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), held_requests=set(),
                           hold_successors={}, subscribers={"viewer": 1}, parked=set())
    batch = asyncio.run(session_queue_batch.ready_batch(None, None, live, rows))
    assert [r["admission_id"] for r in batch] == [r["admission_id"] for r in rows]
    claim = session_queue_batch.compile_claim(batch[0], batch)
    done = completion_payload(claim, {"outcome": "completed"}, "REPLY", {"result": {}})
    return [frame(kind, payload, generation=generation, admission=claim["admission_id"]) for kind, payload in (
        ("message.start", admission_display(claim["payload"])), ("message.delta", {"text": "REPLY"}),
        ("message.complete", done))]


def _receipts(client, answer):
    real = client.rpc

    async def rpc(method, *, _timeout=None, **params):
        if method == "prompt.receipt":
            client.calls.append((method, params))
            return {"admission_id": params["admission_id"], **answer()}
        return await real(method, _timeout=_timeout, **params)
    client.rpc = rpc


def _pending(status, generation):
    return {"jsonrpc": "2.0", "method": "event", "params": {
        "type": "session.info", "session_id": SID, "payload": {"pending": [
            {"admission_id": "adm-1", "status": status, "input_id": "u", "text": "my ask",
             "execution_generation": generation}]}}}


SETTLED = {"status": "terminal", "outcome": "completed", "execution_generation": 28,
           "result": {"final_response": "REPLY", "completed": True}}


def _run(agent, text):
    out = {}
    thread = threading.Thread(target=lambda: out.update(agent.run_conversation(text, conversation_history=[])),
                              daemon=True)
    thread.start()
    thread.join(8)
    waiting = thread.is_alive()
    agent._turn = None  # let a stuck pump go
    thread.join(3)
    assert not waiting, "the terminal still waits for a completion that never names its prompt"
    return out


@pytest.mark.parametrize("rows", [[NOTICE, PROMPT], [NOTICE, PROMPT, dict(NOTICE, seq=3, admission_id="adm-late")]])
def test_a_queue_prompt_merged_behind_a_notice_streams_its_reply_and_ends(monkeypatch, rows):
    conn, client = _connected()
    started = {"status": "started", "execution_generation": 28}
    _receipts(client, lambda: started)
    try:
        cli, state = _idle_cli(conn), conn.state(SID)
        start, *rest = _merged_turn(monkeypatch, rows, 28)
        state.queued_inputs["adm-user"] = "my ask"
        _play(conn, client, [start])
        state.pending_seq += 1
        cli._drain_process_notifications("cli-idle")
        item = cli._pending_input.get_nowait()
        assert item.admission_id == "adm-user"
        _play(conn, client, rest)
        started = SETTLED
        deltas = []
        agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=deltas.append)
        result = _run(agent, cli._tui_unwrap_input(item)[0])
        assert result["final_response"] == "REPLY" and not result["interrupted"]
        assert "".join(d for d in deltas if d) == "REPLY"
        assert "prompt.submit" not in [method for method, _ in client.calls]
    finally:
        conn.close()


@pytest.mark.parametrize("listed", [True, False], ids=["pending-list-seen", "pending-list-missed"])
def test_a_typed_prompt_merged_behind_a_notice_shows_its_reply_once(monkeypatch, listed):
    """Submitted directly (``adm-1``) while the owner was busy: the published list names the execution; when
    that list never came, the receipt read at the other admission's completion ends the turn."""
    conn, client = _connected()
    _receipts(client, lambda: SETTLED)
    try:
        start, *rest = _merged_turn(monkeypatch, [NOTICE, dict(PROMPT, admission_id="adm-1")], 28)
        client.script = [_pending("queued", None), start, *([_pending("started", 28)] if listed else []), *rest]
        deltas = []
        agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=deltas.append)
        result = _run(agent, "my ask")
        assert result["final_response"] == "REPLY" and not result["interrupted"]
        assert "".join(d for d in deltas if d) == "REPLY"
    finally:
        conn.close()


def test_a_notice_turn_run_ahead_on_its_own_does_not_end_this_prompts_turn():
    """Not merged: the notice ran alone (generation 27) and the prompt is still queued behind it."""
    conn, client = _connected()
    answers = [{"status": "queued"}, dict(SETTLED, result={"final_response": "MINE", "completed": True})]
    _receipts(client, lambda: answers.pop(0) if len(answers) > 1 else answers[0])
    try:
        client.script = [
            _pending("queued", None),
            frame("message.start", {}, generation=27, admission="adm-notice"),
            frame("message.delta", {"text": "THEIRS"}, generation=27, admission="adm-notice"),
            frame("message.complete", {"text": "THEIRS", "status": "complete"}, generation=27, admission="adm-notice"),
            _pending("started", 28), frame("message.start", {}, generation=28),
            frame("message.delta", {"text": "MINE"}, generation=28),
            frame("message.complete", {"text": "MINE", "status": "complete", "outcome": "completed"}, generation=28)]
        deltas = []
        agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=deltas.append)
        assert _run(agent, "my ask")["final_response"] == "MINE"
        assert "".join(d for d in deltas if d) == "MINE"
    finally:
        conn.close()


def test_a_notice_turn_read_after_this_prompts_own_turn_ended_does_not_cut_its_stream():
    """A terminal reading behind: its own turn (generation 28) had already settled when it read the end of the
    notice's (27). That receipt is not the notice turn's: the prompt's own frames still follow and are shown."""
    conn, client = _connected()
    _receipts(client, lambda: SETTLED)
    try:
        client.script = [
            frame("message.start", {}, generation=27, admission="adm-notice"),
            frame("message.complete", {"text": "THEIRS", "status": "complete"}, generation=27, admission="adm-notice"),
            frame("message.start", {}, generation=28), frame("message.delta", {"text": "REP"}, generation=28),
            frame("message.delta", {"text": "LY"}, generation=28),
            frame("message.complete", {"text": "REPLY", "status": "complete", "outcome": "completed"}, generation=28)]
        deltas = []
        agent = GatewayAgent(connection=conn, session_id=SID, stream_delta_callback=deltas.append)
        assert _run(agent, "my ask")["final_response"] == "REPLY"
        assert [d for d in deltas if d] == ["REP", "LY"]
    finally:
        conn.close()
