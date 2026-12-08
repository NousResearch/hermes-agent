"""``approval.pending`` must not block the WS serial lane behind a cold agent build (#164776).

On the legacy ``tui_gateway`` dispatch path, ``approval.pending`` used ``_sess()``, which calls
``_wait_agent()`` (up to 30 s) whenever a session's agent is still building. Because
``approval.pending`` runs on the socket's serial lane, every control frame behind it (such as
``session.create`` for a brand-new chat) stalled until the cold build finished.

With no built agent yet, no tool approval can be pending; ``approval.pending`` resolves the
session with ``_sess_nowait`` and answers ``{"approvals": []}`` immediately.
"""

from __future__ import annotations

import concurrent.futures
import threading

import pytest

from approval import gate as approval
from tui_gateway import server


@pytest.fixture
def clean_sessions():
    added: list[str] = []
    yield added
    with server._sessions_lock:
        for sid in added:
            server._sessions.pop(sid, None)


def test_approval_pending_returns_empty_without_waiting_on_cold_build(clean_sessions, monkeypatch):
    """While ``agent_ready`` is still unset, ``approval.pending`` must return immediately."""
    sid = "sess-cold-build"
    ready = threading.Event()
    with server._sessions_lock:
        server._sessions[sid] = {
            "agent": None,
            "agent_ready": ready,
            "agent_build_started": True,
            "session_key": "key-cold-build",
            "history": [],
        }
    clean_sessions.append(sid)

    listed: list[str] = []
    monkeypatch.setattr(
        approval,
        "list_gateway_approvals",
        lambda key: listed.append(key) or [{"request_id": "unexpected"}],
    )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        fut = pool.submit(
            server.handle_request,
            {"id": "req-cold", "method": "approval.pending", "params": {"session_id": sid}},
        )
        try:
            resp = fut.result(timeout=2.0)
        except concurrent.futures.TimeoutError:
            pytest.fail("approval.pending blocked on _wait_agent while agent build was in flight")
        assert resp == {"jsonrpc": "2.0", "id": "req-cold", "result": {"approvals": []}}
        assert listed == []
    finally:
        ready.set()
        pool.shutdown(wait=True)


def test_approval_pending_lists_approvals_once_agent_is_built(clean_sessions, monkeypatch):
    sid = "sess-agent-built"
    ready = threading.Event()
    ready.set()
    with server._sessions_lock:
        server._sessions[sid] = {
            "agent": object(),
            "agent_ready": ready,
            "session_key": "key-agent-built",
            "history": [],
        }
    clean_sessions.append(sid)

    pending = [{"request_id": "req-1", "command": "rm -rf /tmp/test"}]
    monkeypatch.setattr(
        approval,
        "list_gateway_approvals",
        lambda key: pending if key == "key-agent-built" else [],
    )

    resp = server.handle_request(
        {"id": "req-built", "method": "approval.pending", "params": {"session_id": sid}}
    )
    assert resp == {"jsonrpc": "2.0", "id": "req-built", "result": {"approvals": pending}}


def test_approval_pending_unknown_session_returns_4001():
    resp = server.handle_request(
        {"id": "req-missing", "method": "approval.pending", "params": {"session_id": "no-such-session"}}
    )
    assert resp["id"] == "req-missing"
    assert resp["error"]["code"] == 4001
    assert "session not found" in resp["error"]["message"]
