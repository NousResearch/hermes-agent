"""The connection's loop thread tracks each session's next-prompt suggestion from the frames it reads,
in wire order, and still queues every frame for the turn pump or idle tick that consumes it."""
import pytest

from hermes_cli.gateway_connection import GatewayConnection, SessionState
from hermes_cli.prompt_suggestion import EMPTY_PROMPT_SUGGESTION, offered_prompt_suggestion
from tests.hermes_cli.test_gateway_connection_reconnect import Gateway
from tests.waiting import wait_until


@pytest.fixture
def conn():
    connection = GatewayConnection(connect=Gateway().dial)
    connection.start(5)
    yield connection
    connection.close()


def _event(session_id, kind, payload):
    return {"jsonrpc": "2.0", "method": "event", "params": {"session_id": session_id, "type": kind, "payload": payload}}


def _offered(state):
    return offered_prompt_suggestion(state.prompt_suggestion, has_draft=False)


def test_a_suggestion_after_the_turn_is_tracked_per_session_and_repaints_once(conn):
    life = conn._live[0]
    mine, other = conn.state("s"), conn.state("other")
    repaints = []
    mine.suggestion_listeners.append(lambda: repaints.append("s"))
    other.suggestion_listeners.append(lambda: repaints.append("other"))
    frames = [_event("s", "message.start", {"turn_id": "t1"}), _event("s", "message.complete", {"text": "ok"}),
              _event("other", "prompt.suggestion", {"text": "elsewhere", "turn_id": "t1"}),
              _event("s", "prompt.suggestion", {"text": "run the tests", "turn_id": "t1"})]
    for frame in frames:
        conn.loop.call_soon_threadsafe(life.events.put_nowait, frame)
    wait_until(lambda: _offered(mine) == "run the tests", timeout=5)
    assert _offered(other) is None  # no start of its own: a suggestion never crosses sessions
    assert repaints == ["s"]
    queued = []

    def drained():
        while not conn.events.empty():
            queued.append(conn.events.get_nowait())
        return len(queued) == len(frames)

    wait_until(drained, timeout=5)
    assert queued == frames  # the consumers still read every frame, in order


def test_the_next_turn_start_clears_it_and_a_late_one_for_the_old_turn_is_dropped():
    state, repaints = SessionState("s"), []
    state.suggestion_listeners.append(lambda: repaints.append(1))
    for kind, payload in (("message.start", {"turn_id": "t1"}), ("message.complete", {}),
                          ("prompt.suggestion", {"text": "a", "turn_id": "t1"})):
        state.apply_event(kind, payload)
    assert _offered(state) == "a" and repaints == [1]
    state.apply_event("message.start", {"turn_id": "t2"})
    assert _offered(state) is None
    state.apply_event("prompt.suggestion", {"text": "stale", "turn_id": "t1"})
    assert _offered(state) is None and repaints == [1]  # nothing changed: no repaint


def test_a_new_state_starts_empty():
    state = SessionState("s")
    assert state.prompt_suggestion == EMPTY_PROMPT_SUGGESTION
    state.apply_event("prompt.suggestion", {"text": "x", "turn_id": "t"})  # no turn seen yet
    assert _offered(state) is None


def test_adopt_snapshot_clears_a_stale_suggestion_and_repaints():
    state, repaints = SessionState("s"), []
    state.suggestion_listeners.append(lambda: repaints.append(1))
    for kind, payload in (("message.start", {"turn_id": "t1"}), ("message.complete", {}),
                          ("prompt.suggestion", {"text": "old ghost", "turn_id": "t1"})):
        state.apply_event(kind, payload)
    assert _offered(state) == "old ghost" and repaints == [1]
    state.adopt_snapshot({"info": {}, "messages": []})
    assert _offered(state) is None and repaints == [1, 1]
