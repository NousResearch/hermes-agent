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


@pytest.mark.parametrize(("method", "params", "result"), [
    ("approval.pending", {"session_id": "local-owned", "profile": None},
     {"approvals": [{"request_id": "req-9", "command": "rm x", "description": "d", "choices": ["once"]}]}),
    ("approval.received", {"session_id": "local-owned", "request_id": "req-9"}, {"acknowledged": True}),
])
def test_gateway_owned_session_asks_its_owner(monkeypatch, method, params, result):
    """#166233: a chat the gateway owns is not in this sidecar's memory; its owner answers."""
    from tui_gateway import owner_forward
    calls = []
    monkeypatch.setattr(owner_forward, "discover_owner", lambda home: "endpoint")
    monkeypatch.setattr(owner_forward, "forward_rpc",
                        lambda home, endpoint, m, p: calls.append((endpoint, m, p)) or result)
    resp = server.handle_request({"id": "r", "method": method, "params": params})
    assert resp == {"jsonrpc": "2.0", "id": "r", "result": result}
    assert calls == [("endpoint", method, params)]


def test_gateway_owned_session_without_owner_keeps_4001(monkeypatch):
    from tui_gateway import owner_forward

    def gone(home):
        raise owner_forward.OwnerNotRunning("stopped")
    monkeypatch.setattr(owner_forward, "discover_owner", gone)
    resp = server.handle_request({"id": "r", "method": "approval.pending", "params": {"session_id": "x"}})
    assert resp["error"]["code"] == 4001


@pytest.mark.parametrize("method", ["approval.pending", "approval.received"])
def test_approval_forwarding_runs_off_serial_dispatch_lane(monkeypatch, method):
    """Blocked owner RPCs must not stall the WebSocket serial dispatch lane."""
    from tui_gateway import owner_forward

    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(owner_forward, "discover_owner", lambda home: "endpoint")
    monkeypatch.setattr(
        owner_forward,
        "forward_rpc",
        lambda home, ep, m, p: (entered.set(), release.wait(5.0)) and {"approvals": []},
    )
    try:
        # Pool-routed methods return None immediately so the reader stays free.
        immediate = vars(server)["dispatch"](
            {"id": "r-blk", "method": method, "params": {"session_id": "local-owned"}},
            transport=server._DropTransport(),
        )
        assert immediate is None
        assert entered.wait(2.0)
    finally:
        release.set()
