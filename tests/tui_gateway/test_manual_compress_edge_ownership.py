"""A pinned manual ``/compress`` settles with exactly one closing edge: its own typed one.

The engine reports its own untyped ``compacted`` (``lifecycle.complete(force_terminal=True)``) when a feasibility
check rejects the attempt, before the manual edges report the failure. Relayed as is, a viewer that waits for the
first closing edge settles the rejected ``/compress`` as a success. While ``ManualCompactionEdges`` owns the session,
the host drops that callback; outside it (automatic compaction) the callback goes out unchanged.

No unittest.mock: the real ``session.compress`` handler, the real status callback and edges; ``_emit`` is replaced by
a recorder and the compressor run by a scripted function.
"""

from __future__ import annotations

import threading

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from agent.compaction.conversation_compression import COMPACTION_DONE_STATUS
from agent.compaction.ui.display import MANUAL_EDGES_OWNER_KEY, ManualCompactionEdges
from tui_gateway import server


class _Agent:
    """The agent attributes ``_compress_live`` reads (no model, no client)."""

    session_id = "stored"
    tools = None
    _cached_system_prompt = ""
    _last_compression_outcome = None
    context_compressor = None


def _session(history: list) -> dict:
    return {"agent": _Agent(), "history": history, "history_lock": threading.Lock(), "history_version": 0,
            "session_key": "stored", "running": False}


@pytest.fixture()
def recorded(monkeypatch):
    events: list[dict] = []
    monkeypatch.setattr(server, "_emit", lambda event, sid, payload=None: events.append(
        {"event": event, **(payload or {})}) if event == "status.update" else None)
    monkeypatch.setattr(server, "_agent_presentation_enabled", lambda sid, diagnostic=False: True)
    monkeypatch.setattr(server, "_session_info", lambda _agent, *a: {})
    monkeypatch.setattr(server, "_sync_session_key_after_compress", lambda *a: None)
    monkeypatch.setitem(server._sessions, "sid", None)
    return events


def _history(n: int) -> list:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " * 20} for i in range(n)]


@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(n=st.integers(min_value=4, max_value=9), engine_edges=st.integers(min_value=1, max_value=3))
def test_a_rejected_manual_compress_closes_once_as_failed(recorded, monkeypatch, n, engine_edges):
    recorded.clear()
    session = _session(_history(n))
    server._sessions["sid"] = session

    def reject(sess, *_a, **_kw):
        for _ in range(engine_edges):  # the engine's own forced terminal, before the rejection surfaces
            server._agent_status_update("sid", "compacted", COMPACTION_DONE_STATUS)
        raise RuntimeError("feasibility check rejected the attempt")

    monkeypatch.setattr(server, "_compress_session_history", reject)
    with pytest.raises(RuntimeError):
        server._compress_live("1", "sid", session, "")
    closing = [e for e in recorded if e["kind"] == "compacted"]
    assert [e.get("outcome") for e in closing] == ["failed"]
    assert MANUAL_EDGES_OWNER_KEY not in session  # ownership ends with the edges, success or raise
    # After the manual run, the engine's callback (automatic compaction) goes out as before.
    server._agent_status_update("sid", "compacted", COMPACTION_DONE_STATUS)
    assert recorded[-1] == {"event": "status.update", "kind": "compacted", "text": COMPACTION_DONE_STATUS}


@given(n=st.integers(min_value=0, max_value=8))
def test_only_pinned_edges_claim_the_session(n):
    owner: dict = {}
    seen: list = []
    with ManualCompactionEdges(seen.append, n, owner=owner) as edges:
        assert (MANUAL_EDGES_OWNER_KEY in owner) is edges.pinned is (n >= 4)
    assert MANUAL_EDGES_OWNER_KEY not in owner
    assert len(seen) == (2 if n >= 4 else 0)
