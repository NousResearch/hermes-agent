"""Saved process marks wait for their own rows, never for other sessions' managed calls.

``record_process_marks_saved`` used to end with ``subscribers.flush()``: a process-wide barrier
that also waits for every managed tool/LLM call in flight in ANY session. Starting an OAuth sign-in
from Desktop records a ``provider_setup started`` row that way, so with shared metrics on, the
``/api/providers/oauth/{id}/start`` request stalled behind another session's long tool until
Desktop's 30s backend timeout fired.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

from agent import relay_runtime
from hermes_cli import plugins
from hermes_cli.observability import relay_shared_metrics
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from hermes_cli.plugins import PluginManager

# Well under the 60s wait bound the tests set: a prompt return, not a timed-out one.
_PROMPT = 5.0
_ROW = ("hermes.process.exit", {"crash_class": "none", "exit_kind": "killed", "process_kind": "gateway"})


def _enable(monkeypatch, tmp_path, config: dict[str, Any]) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    monkeypatch.setattr("hermes_cli.config.read_raw_config_readonly", lambda: config)
    # A store or delivery that never answers would otherwise end at the timeout and look prompt.
    monkeypatch.setattr(relay_shared_metrics, "_SAVED_WAIT_TIMEOUT", 60.0, raising=False)
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()
    manager = PluginManager()
    manager._discovered = True  # a runtime with ZERO plugins loaded (#64178)
    monkeypatch.setattr(plugins, "_plugin_manager", manager)


@pytest.fixture
def real_relay(tmp_path, monkeypatch):
    relay = pytest.importorskip("nemo_relay")
    if getattr(relay, "_native", None) is None:
        pytest.skip("NeMo Relay native binding is unavailable on this platform")
    _enable(monkeypatch, tmp_path, {"telemetry": {"shared_metrics": {"enabled": True}}})
    yield relay
    relay_shared_metrics._reset_for_tests()
    relay_runtime._reset_for_tests()


@pytest.fixture
def open_tool_call(real_relay):
    """A managed tool call another session has in flight; ``subscribers.flush()`` waits for it."""
    # As in a running gateway, the metrics subscriber is registered before the tool starts.
    assert relay_shared_metrics._get_runtime(retry_failed=True) is not None
    entered, release = threading.Event(), threading.Event()

    def tool(_args):
        entered.set()
        release.wait(30)
        return real_relay.ToolExecutionResult({"ok": True})

    async def run() -> None:
        await real_relay.tools.execute("long_running_tool", {}, tool)

    worker = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
    worker.start()
    assert entered.wait(_PROMPT), "the managed tool call never started"
    yield
    release.set()
    worker.join(_PROMPT)


def _returns_promptly(call: Callable[[], Any]) -> Any:
    """Run ``call`` off-thread; fail (instead of hanging the test) when it does not return promptly."""
    result: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            result["value"] = call()
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(_PROMPT), "blocked behind a managed call it does not own"
    return result.get("value")


def _stored(metric_name: str) -> list[tuple[dict, int]]:
    return [
        (row["dimensions"], row["value"])
        for row in SharedMetricsStore().counter_snapshot()
        if row["metric_name"] == metric_name
    ]


def test_saved_marks_do_not_wait_for_another_sessions_open_tool(real_relay, open_tool_call):
    assert _returns_promptly(lambda: relay_shared_metrics.record_process_marks_saved([_ROW])) == 1
    assert _stored(_ROW[0]) == [(_ROW[1], 1)]


def test_a_failed_store_write_reports_unsaved_at_once(real_relay, open_tool_call, monkeypatch):
    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SharedMetricsStore, "record_counter", locked)
    assert _returns_promptly(lambda: relay_shared_metrics.record_process_marks_saved([_ROW])) == 0


def test_disabling_collection_wakes_a_caller_waiting_on_its_marks(real_relay, monkeypatch):
    """Delivery is queued (never arrives here); turning shared metrics off must not strand the caller."""
    runtime = relay_shared_metrics._get_runtime(retry_failed=True)
    assert runtime is not None
    emitted = threading.Event()
    monkeypatch.setattr(real_relay.scope, "event", lambda *_args, **_kwargs: emitted.set())
    result: dict[str, Any] = {}
    done = threading.Event()

    def record() -> None:
        result["saved"] = runtime.record_process_marks_saved([_ROW])
        done.set()

    threading.Thread(target=record, daemon=True).start()
    assert emitted.wait(_PROMPT)
    monkeypatch.setattr("hermes_cli.config.read_raw_config_readonly", dict)
    assert relay_shared_metrics.enabled() is False  # the opt-out tears the runtime down
    assert done.wait(_PROMPT), "the waiter outlived collection"
    assert result["saved"] == 0


def test_shutdown_wakes_waiters_and_does_not_stall_late_marks(real_relay, monkeypatch):
    """Normal shutdown deregisters the subscriber; it must wake in-flight and post-shutdown callers."""
    runtime = relay_shared_metrics._get_runtime(retry_failed=True)
    assert runtime is not None
    emitted = threading.Event()
    monkeypatch.setattr(real_relay.scope, "event", lambda *_args, **_kwargs: emitted.set())
    result: dict[str, Any] = {}
    done = threading.Event()

    def record() -> None:
        result["saved"] = runtime.record_process_marks_saved([_ROW])
        done.set()

    threading.Thread(target=record, daemon=True).start()
    assert emitted.wait(_PROMPT)
    relay_shared_metrics.shutdown_runtimes()
    assert done.wait(_PROMPT), "the waiter outlived shutdown"
    assert result["saved"] == 0
    assert _returns_promptly(lambda: relay_shared_metrics.record_process_marks_saved([_ROW])) == 0


def test_oauth_start_returns_while_another_session_runs_a_long_tool(real_relay, open_tool_call, monkeypatch):
    import hermes_cli.web_routers.oauth as routes
    from hermes_cli.observability import shared_metrics_setup
    from hermes_cli.web_server import _SESSION_TOKEN, app

    monkeypatch.setattr(shared_metrics_setup, "web_setup_surface", lambda: "desktop")
    started: list[str] = []

    async def device_code_started(provider_id: str, profile: str | None = None) -> dict[str, Any]:
        sid, _ = routes._new_oauth_session(provider_id, "device_code", profile=profile)
        started.append(sid)
        return {"session_id": sid, "flow": "device_code", "user_code": "ABCD-1234"}

    monkeypatch.setattr(routes, "_start_device_code_flow", device_code_started)
    client = TestClient(app)
    try:
        response = _returns_promptly(lambda: client.post(
            "/api/providers/oauth/openai-codex/start", headers={"X-Hermes-Session-Token": _SESSION_TOKEN},
        ))
    finally:
        with routes._oauth_sessions_lock:
            for sid in started:
                routes._oauth_sessions.pop(sid, None)
    assert response.status_code == 200, response.text
    assert response.json()["session_id"] == started[0]
    [(dimensions, value)] = _stored("hermes.provider_setup.count")
    assert (dimensions["event"], dimensions["surface"], value) == ("started", "desktop", 1)


def test_late_mark_after_timeout_is_dropped_so_receipt_retry_counts_once(real_relay, tmp_path, monkeypatch):
    """A mark delivered after its waiter timed out must not persist: retrying the receipt counts once."""
    from hermes_cli.observability import shared_metrics_install_run as install_run

    home = Path(tmp_path / "hermes-home")
    now = int(time.time())
    receipt_dir = install_run.pending_installs_dir(home)
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt = receipt_dir / "install.json"
    receipt.write_text(json.dumps({
        "id": "a" * 32,
        "installer": "install_sh",
        "outcome": "success",
        "failed_stage": "none",
        "failure_class": "none",
        "started_at": now - 10,
        "finished_at": now,
    }), encoding="utf-8")

    # Ensure the runtime is live before delaying the first emit past the wait bound.
    assert relay_shared_metrics._get_runtime(retry_failed=True) is not None
    orig_event = real_relay.scope.event
    delayed: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def hold_first(*args: Any, **kwargs: Any) -> Any:
        if not delayed:
            delayed.append((args, kwargs))
            return None
        return orig_event(*args, **kwargs)

    monkeypatch.setattr(real_relay.scope, "event", hold_first)
    monkeypatch.setattr(relay_shared_metrics, "_SAVED_WAIT_TIMEOUT", 0.05, raising=False)
    install_run.report_pending_installs(home)
    assert len(delayed) == 1
    assert receipt.exists(), "timed-out receipt must remain on disk for retry"

    # Now deliver the expired original mark on Relay, then send a fresh mark so we know Relay processed it.
    monkeypatch.setattr(real_relay.scope, "event", orig_event)
    monkeypatch.setattr(relay_shared_metrics, "_SAVED_WAIT_TIMEOUT", 60.0, raising=False)
    orig_event(*delayed[0][0], **delayed[0][1])
    assert _returns_promptly(lambda: relay_shared_metrics.record_process_marks_saved([_ROW])) == 1
    assert _stored("hermes.install.run") == [], "expired mark must not persist after timeout"

    # Retrying the receipt counts the install once, not twice.
    install_run.report_pending_installs(home)
    assert not receipt.exists()
    [(dimensions, value)] = _stored("hermes.install.run")
    assert (dimensions["installer"], dimensions["outcome"], value) == ("install_sh", "success", 1)
