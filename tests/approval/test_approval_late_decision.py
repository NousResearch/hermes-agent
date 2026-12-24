"""A decision that arrives after the requesting tool call was cancelled or timed out
must not execute anything (no command run, no approval record).

The smart-approval guardian runs synchronously inside the tool worker thread. The tool
executor's deadline (or an interrupt) abandons that worker and sets its per-thread interrupt
bit (``_interrupt_worker_tids``); a guardian call or human answer that arrives later must be
refused at the gate, not applied.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from approval import context as approval_context
from approval import gate as A
from approval.detection import patterns as approval_patterns
from tools import context as tools_context


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    with tools_context._lock:
        tools_context._interrupted_threads.clear()
    with A._lock:
        A._gateway_queues.clear()
        A._gateway_notify_cbs.clear()
        A._session_approved.clear()
        A._permanent_approved.clear()
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(
        A, "detect_dangerous_command",
        lambda command: (True, "late-decision-danger", f"risk:{command}"),
    )
    monkeypatch.setattr(
        approval_patterns, "detect_dangerous_command",
        lambda command: (True, "late-decision-danger", f"risk:{command}"),
    )
    yield
    with tools_context._lock:
        tools_context._interrupted_threads.clear()
    with A._lock:
        A._gateway_queues.clear()
        A._gateway_notify_cbs.clear()
        A._session_approved.clear()
        A._permanent_approved.clear()


def _register_notify(session_key: str):
    with A._lock:
        A._gateway_notify_cbs[session_key] = lambda _data: None


def test_late_smart_approve_after_cancellation_is_not_applied(monkeypatch):
    """The guardian verdict returns APPROVE after the executor marked the call abandoned."""
    session_key = "late-smart-approve"
    token = approval_context.set_current_session_key(session_key)
    _register_notify(session_key)

    def late_verdict(*_args, **_kwargs):
        tools_context.set_interrupt(True)  # executor abandonment on this worker thread
        return "approve"

    monkeypatch.setattr(A, "_smart_verdict", late_verdict)
    try:
        result = A.check_all_command_guards("echo late-command", "local")
    finally:
        approval_context.reset_current_session_key(token)

    assert result["approved"] is False, result
    assert not result.get("smart_approved")
    assert result.get("outcome") == "cancelled"
    assert "cancelled or timed out" in result["message"]
    with A._lock:
        assert "late-decision-danger" not in A._session_approved.get(session_key, set())
        assert "late-decision-danger" not in A._permanent_approved


def test_late_human_approve_after_cancellation_is_not_persisted(monkeypatch):
    """A gateway answer that lands after abandonment must not approve or persist a grant."""
    session_key = "late-human-approve"
    token = approval_context.set_current_session_key(session_key)
    _register_notify(session_key)
    monkeypatch.setattr(A, "_smart_verdict", lambda *a, **k: "escalate")

    def late_decision(*_args, **_kwargs):
        tools_context.set_interrupt(True)  # executor abandonment on this worker thread
        return {"resolved": True, "choice": "session", "reason": None}

    monkeypatch.setattr(A, "_await_gateway_decision", late_decision)
    try:
        result = A.check_all_command_guards("echo late-command", "local")
    finally:
        approval_context.reset_current_session_key(token)

    assert result["approved"] is False, result
    assert result.get("outcome") == "cancelled"
    with A._lock:
        assert "late-decision-danger" not in A._session_approved.get(session_key, set())
        assert "late-decision-danger" not in A._permanent_approved


def test_late_verdict_after_timeout_does_not_dispatch_terminal_command(monkeypatch):
    """End to end: the guardian's APPROVE arrives after the tool call was abandoned; no command runs."""
    from terminal_backends.local import LocalEnvironment
    from tools import terminal_tool as tt

    session_key = "late-terminal-dispatch"
    _register_notify(session_key)

    guardian_started, release_guardian = threading.Event(), threading.Event()
    worker_tid: dict[str, int] = {}
    executed: list[str] = []

    def late_verdict(*_args, **_kwargs):
        worker_tid["tid"] = threading.current_thread().ident
        guardian_started.set()
        assert release_guardian.wait(10), "test never released the guardian"
        return "approve"

    def record_execute(self, command, **_kwargs):
        executed.append(command)
        return {"output": "ran", "returncode": 0}

    monkeypatch.setattr(A, "_smart_verdict", late_verdict)
    monkeypatch.setattr(LocalEnvironment, "execute", record_execute)

    holder: dict[str, str] = {}

    def worker():
        session_token = approval_context.set_current_session_key(session_key)
        try:
            holder["result"] = tt.terminal_tool(command="echo late-dispatch", task_id="late-task")
        finally:
            approval_context.reset_current_session_key(session_token)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert guardian_started.wait(10), "guardian was never reached"
        # What the tool executor does when the call times out / is cancelled while the
        # guardian is still in flight.
        tools_context.set_interrupt(True, worker_tid["tid"])
        release_guardian.set()
        thread.join(timeout=20)
    finally:
        release_guardian.set()
        tools_context.set_interrupt(False)

    assert not thread.is_alive(), "terminal tool did not return"
    assert executed == [], f"late verdict dispatched the command: {executed}"
    result = json.loads(holder["result"])
    assert result.get("status") == "blocked", result


class _FakeGuardianClient:
    """SDK-boundary fake that blocks in the real guardian send until the test releases it."""

    def __init__(self, base_url, *, started, release, tid_slot):
        self.base_url = base_url
        self.max_retries = 0
        self._client = SimpleNamespace(follow_redirects=False)
        self.sends = []
        self.closed = False
        self.started = started
        self.release = release
        self.tid_slot = tid_slot
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sends.append(dict(kwargs))
        self.started.set()
        self.release.wait(10)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="APPROVE"))],
            model="qwen4-approval",
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    def close(self):
        self.closed = True


def test_late_guardian_approve_after_interrupt_does_not_dispatch_or_grant(tmp_path, monkeypatch):
    """Real guardian + real gate: APPROVE landing after the worker was cancelled is refused."""
    from agent import auxiliary_client as aux
    from terminal_backends.local import LocalEnvironment
    from tools import terminal_tool as tt
    import hermes_cli.config as hc

    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "approvals:\n  mode: smart\n"
        "auxiliary:\n  approval:\n    provider: custom\n"
        "    base_url: http://127.0.0.1:18080/v1\n    model: qwen4-approval\n    timeout: 5.0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    hc._LOAD_CONFIG_CACHE.clear()
    aux._client_cache.clear()

    session_key = "late-real-guardian"
    _register_notify(session_key)
    started, release = threading.Event(), threading.Event()
    tid_slot: dict[str, int] = {}
    created = []

    def factory(*, api_key, base_url, async_mode=False, **kwargs):
        http_client = kwargs.get("http_client")
        if http_client is not None:
            try:
                http_client.close()
            except Exception:
                pass
        client = _FakeGuardianClient(base_url, started=started, release=release, tid_slot=tid_slot)
        created.append(client)
        return client

    monkeypatch.setattr(aux, "_create_openai_client", factory)
    executed: list[str] = []

    def record_execute(self, command, **_kwargs):
        executed.append(command)
        return {"output": "ran", "returncode": 0}

    monkeypatch.setattr(LocalEnvironment, "execute", record_execute)
    holder: dict[str, str] = {}

    def worker():
        session_token = approval_context.set_current_session_key(session_key)
        tid_slot["tid"] = threading.current_thread().ident
        try:
            holder["result"] = tt.terminal_tool(command="echo late-real-dispatch", task_id="late-real-task")
        finally:
            approval_context.reset_current_session_key(session_token)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    started_at = time.monotonic()
    try:
        assert started.wait(10), "real guardian send was never reached"
        tools_context.set_interrupt(True, tid_slot["tid"])
        release.set()
        thread.join(timeout=20)
    finally:
        release.set()
        tools_context.set_interrupt(False)
    elapsed = time.monotonic() - started_at

    assert not thread.is_alive(), "terminal tool did not return"
    assert elapsed < 10.0
    assert executed == [], f"late guardian verdict dispatched the command: {executed}"
    assert len(created) == 1 and len(created[0].sends) == 1
    assert created[0].sends[0].get("stream") is not True
    result = json.loads(holder["result"])
    assert result.get("status") == "blocked", result
    assert "cancelled or timed out" in str(result.get("error") or result.get("message"))
    with A._lock:
        assert "late-decision-danger" not in A._session_approved.get(session_key, set())
        assert "late-decision-danger" not in A._permanent_approved
