"""Classic CLI (`hermes`, `hermes chat` -> GatewayAgent) across a ``session.replay_gap``: it re-attaches, shows
the settled reply once and never leaves a later turn waiting on a retired subscription. A recovery belongs
to its turn: a session switch, a later turn or Ctrl-C's settle bound ends it before it sends or paints."""
import asyncio
import contextlib
import threading

import pytest

from tests.gateway.fixtures.replay_gap_owner import FINAL, Owner, frame_cap  # frame_cap: autouse
from tests.hermes_cli.test_gateway_agent import SID, FakeClient, connect_with, frame

GAP = frame("session.replay_gap", {}, admission=None)


def run_turn(agent, text, timeout):
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("result", agent.run_conversation(text)), daemon=True)
    worker.start()
    worker.join(timeout)
    return out.get("result")


def test_turn_ended_in_the_hole_reports_the_answer_and_the_next_turn_streams(tmp_path):
    from hermes_cli.gateway_agent import GatewayAgent
    from hermes_cli.gateway_connection import GatewayConnection
    owners, streamed = [], []

    @contextlib.asynccontextmanager
    async def connect():
        owners.append(Owner(tmp_path / "state.db"))
        yield owners[-1]

    connection = GatewayConnection(connect=connect)
    connection.start(timeout=30)
    try:
        connection.state("s").adopt_snapshot(connection.call("session.resume", session_id="s"))
        agent = GatewayAgent(connection=connection, session_id="s")
        agent.stream_delta_callback = streamed.append
        first = run_turn(agent, "write a long answer", 30)
        assert owners[0].gaps, "probe did not overflow the fanout (vacuous)"
        assert first is not None and not first["failed"] and first["final_response"] == FINAL, first
        assert "".join(t for t in streamed if t) == FINAL, "hole or duplicate"
        streamed.clear()
        second = run_turn(agent, "and a short one", 15)
        assert second is not None, "turn 2 hangs: the gap detached the viewer and nothing re-attached"
        assert not second["failed"] and "".join(t for t in streamed if t) == FINAL
    finally:
        owners[0].finish()
        connection.close()


@pytest.fixture
def agents():
    from hermes_cli.gateway_agent import GatewayAgent
    from hermes_cli.gateway_connection import GatewayConnection
    made = []

    def build(script, **kw):
        client = FakeClient(script, result=kw.pop("result", None))
        made.append(GatewayConnection(connect=connect_with(client)))
        made[-1].start(5)
        made[-1].state(SID)  # gaps are counted per attached session
        return GatewayAgent(connection=made[-1], session_id=SID, **kw), client
    yield build
    for connection in made:
        connection.close()


@pytest.mark.parametrize("change", ["session", "interrupt"])
def test_idle_gap_reattach_cannot_submit_abandoned_input(agents, monkeypatch, change):
    entered, release = threading.Event(), threading.Event()
    agent, client = agents([])
    agent.connection.state(SID).gaps = 1  # a gap between turns retired the subscription
    original = client.rpc

    async def rpc(method, **params):
        if method == "session.resume" and params["session_id"] == SID:
            entered.set()
            await asyncio.to_thread(release.wait, 5)
            return {"pending": []}
        return await original(method, **params)

    monkeypatch.setattr(client, "rpc", rpc)
    worker = threading.Thread(target=agent.run_conversation, args=("old question",), daemon=True)
    worker.start()
    try:
        assert entered.wait(2)
        if change == "session":
            agent.session_id = "new-session"
            agent.reset_session_state()
        else:
            monkeypatch.setattr("hermes_cli.gateway_agent.INTERRUPT_SETTLE_SECONDS", 0)
            agent.interrupt()
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive()
    assert not [params for method, params in client.calls if method == "prompt.submit"]


def test_a_turn_past_its_interrupt_settle_bound_still_reads_its_receipt_and_stats(agents, monkeypatch):
    """Ctrl-C's settle bound ends the turn's wait for frames; the end-of-turn ``prompt.receipt`` and
    cumulative ``session.stats`` reads still run (main made both), since the turn still owns the terminal."""
    agent, client = agents([frame("message.delta", {"text": "partial"}), "wait", "wait", "wait", "wait"])
    monkeypatch.setattr("hermes_cli.gateway_agent.INTERRUPT_SETTLE_SECONDS", 0)
    worker = threading.Thread(target=lambda: agent.run_conversation("q"), daemon=True)
    worker.start()
    try:
        deadline = threading.Event()
        while not any(method == "prompt.submit" for method, _ in client.calls) and not deadline.wait(0.01):
            pass
        agent.interrupt()
    finally:
        worker.join(5)
    assert not worker.is_alive()
    methods = [method for method, _ in client.calls]
    assert "prompt.receipt" in methods and "session.stats" in methods, methods


def test_queued_gap_answers_snapshot_before_the_live_duplicate(agents, monkeypatch):
    from tools import terminal_tool

    agent, client = agents([GAP])
    original = client.rpc
    prompt = {"kind": "approval", "prompt_id": "desktop", "execution_generation": 6,
              "choices": ["once", "deny"], "command": "review this"}
    seen = []

    def approve(command, description, **kwargs):
        seen.append((command, agent._generation))
        return "deny"

    async def rpc(method, **params):
        if method == "session.resume":
            return {"pending": [{"admission_id": "adm-1", "status": "queued"}],
                    "prompts": [dict(prompt, kind="clarify", prompt_id="other"), prompt]}
        result = await original(method, **params)
        if method == "approval.respond":
            # The owner cannot start our turn until the snapshot prompt is answered.
            await client.events.put(frame("approval.request", prompt, generation=6, admission="desktop"))
            await client.events.put(frame("message.complete", {"outcome": "completed"}))
            return {"status": "resolved"}
        return result

    monkeypatch.setattr(terminal_tool, "_get_approval_callback", lambda: approve)
    monkeypatch.setattr(client, "rpc", rpc)
    assert run_turn(agent, "queued", 5) is not None
    assert seen == [("review this", 7)]
    assert [p for m, p in client.calls if m.endswith(".respond")] == [
        {"session_id": SID, "execution_generation": 6, "prompt_id": "desktop", "choice": "deny"}]


def test_a_long_streamed_reply_keeps_its_delta_buffers_linear():
    """``turn.shown += text`` on an attribute copied the segment per delta: 200k deltas took ~50 s."""
    import time
    from hermes_cli.gateway_agent import GatewayAgent, _Turn
    agent = GatewayAgent.__new__(GatewayAgent)
    agent.stream_delta_callback, agent._turn = (lambda _text: None), _Turn(SID)
    started = time.monotonic()
    for _ in range(200_000):
        agent._on_delta({"text": "token-text "}, lambda _text: None, {})
    assert time.monotonic() - started < 10
    assert agent._turn.shown == agent._turn.spoken == "token-text " * 200_000


def test_tool_start_closes_a_prefix_whose_separator_fell_in_the_hole(agents, monkeypatch):
    output, final = [], "The answer is 42."
    agent, client = agents([frame("message.delta", {"text": "The answer"}), GAP],
                           result={"final_response": final, "completed": True},
                           stream_delta_callback=output.append,
                           tool_progress_callback=lambda *a, **k: output.append("<tool>"))
    original = client.rpc

    async def rpc(method, **params):
        if method == "session.resume":
            await client.events.put(frame("tool.start", {"name": "read_file", "tool_id": "t", "args": {}}))
            await client.events.put(frame("message.complete", {"text": final, "outcome": "completed"}))
            return {"pending": [{"admission_id": "adm-1", "status": "started"}]}
        return await original(method, **params)

    monkeypatch.setattr(client, "rpc", rpc)
    assert run_turn(agent, "q", 5) is not None
    assert "".join(x for x in output[output.index("<tool>") + 1:] if isinstance(x, str)) == final


def test_a_streamed_interim_lost_in_the_gap_still_shows_a_reused_final(agents, monkeypatch):
    """The gap ate the interim's deltas: the seal's ``already_streamed`` names the server's stream, not
    this terminal. The agent reuses that text as its answer (after a housekeeping tool), so the interim
    is the only carrier left; it must print, and settlement must not paint it a second time."""
    output, printed, final = [], [], "The answer is 42."
    agent, client = agents([frame("message.delta", {"text": "The ans"}), GAP],
                           result={"final_response": final, "completed": True, "response_reused": True},
                           stream_delta_callback=output.append)
    agent._print_fn = printed.append
    original = client.rpc

    async def rpc(method, **params):
        if method == "session.resume":
            await client.events.put(frame("message.interim", {"text": final, "already_streamed": True}))
            await client.events.put(frame("message.complete", {"text": final, "outcome": "completed",
                                                               "response_reused": True}))
            return {"pending": [{"admission_id": "adm-1", "status": "started"}]}
        return await original(method, **params)

    monkeypatch.setattr(client, "rpc", rpc)
    result = run_turn(agent, "q", 5)
    assert result is not None and not result["failed"]
    shown = "".join(x for x in output if isinstance(x, str)) + "".join(printed)
    assert shown.count(final) == 1, (output, printed)
    assert result["response_previewed"] is True  # the printed interim is the answer: no second panel


def test_a_streamed_interim_this_terminal_showed_before_the_gap_prints_once():
    from hermes_cli.gateway_agent import GatewayAgent, _Turn
    agent, output, printed = object.__new__(GatewayAgent), [], []
    agent._turn, agent.stream_delta_callback, agent.interim_assistant_callback = _Turn(SID), output.append, None
    agent._emit_print = lambda text: printed.append(text)
    agent._on_delta({"text": "All of it."}, None, {})
    agent._turn.gapped = True  # the gap fell after the segment's deltas
    agent._on_interim({"text": "All of it.", "already_streamed": True}, None, {})
    assert output == ["All of it.", None] and printed == [] and "All of it." in agent._turn.seen


def test_gap_completes_the_voice_stream_without_terminal_streaming(agents):
    spoken, final = [], "First sentence. Second sentence."
    agent, _ = agents([frame("message.delta", {"text": "First sentence. "}), GAP],
                      result={"final_response": final, "completed": True})
    result = agent.run_conversation("q", stream_callback=spoken.append)
    assert not result["failed"] and result["final_response"] == final
    assert "".join(spoken) == final


@pytest.mark.parametrize("pending", [{"op_id": "op1", "seq": 3, "targets": [{"name": "linear", "state": "initiated"}]}, None])
def test_gap_recovery_restores_or_clears_the_connection_card(agents, monkeypatch, pending):
    """A gap can eat the card's connection.request or its settling update: the resume snapshot's
    pending_connection re-opens the card, and its absence closes a stale one."""
    opened, updates, final = [], [], "done"
    agent, client = agents([GAP], result={"final_response": final, "completed": True},
                           connection_callback=opened.append, connection_update_callback=updates.append)
    original = client.rpc

    async def rpc(method, **params):
        if method == "session.resume":
            await client.events.put(frame("message.complete", {"text": final, "outcome": "completed"}))
            return {"pending": [{"admission_id": "adm-1", "status": "started"}], "pending_connection": pending}
        return await original(method, **params)

    monkeypatch.setattr(client, "rpc", rpc)
    assert run_turn(agent, "connect linear", 5) is not None
    assert (opened, updates) == (([pending], []) if pending else ([], [{"settled": True}]))
