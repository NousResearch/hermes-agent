"""Regression tests for bounded cron post-run cleanup.

A cron worker must release its in-memory dispatch guard even when SQLite or an
agent resource finalizer stops returning after the model turn has ended.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from cron.scheduler import _teardown_cron_agent, run_job
from cron.scheduler_detached_worker import defer_teardown_to_running_worker
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


_RUNTIME = {
    "api_key": "test-key",
    "base_url": "https://example.invalid/v1",
    "provider": "openrouter",
    "api_mode": "chat_completions",
}


@contextmanager
def _owner_execution(db, job, execution_id=None):
    from gateway import session_cron
    from persistence_assembly import profile_scope
    owner = SimpleNamespace(persistence=MagicMock(scope=profile_scope(home=db.db_path.parent),
                                                  sessions=db.sessions))
    token = session_cron._execution.set((owner, "cleanup-session", job["id"], execution_id))
    try:
        yield
    finally:
        session_cron._execution.reset(token)
        owner.persistence.close.assert_not_called()


class HangingStore:
    """A storage interface handle whose lineage read hangs."""

    def __init__(self, release: threading.Event):
        self.release = release
        self.entered = threading.Event()
        self.sessions = self.lineage = self

    def tip(self, _session_id):
        self.entered.set()
        self.release.wait()

    def end(self, *_args, **_kwargs):
        return None

    def close(self):
        return None


class HangingAgent:
    def __init__(self, release: threading.Event):
        self.release = release
        self.entered = threading.Event()

    def close(self):
        self.entered.set()
        self.release.wait()


class TitleHangingStore:
    """A storage interface handle whose title write outlives the cleanup timeout."""

    def __init__(self, release: threading.Event):
        self.release = release
        self.entered = threading.Event()
        self.sessions = self.lineage = self

    def tip(self, _session_id):
        return None

    def set_title(self, _session_id, _title):
        self.entered.set()
        self.release.wait()

    def next_title_in_lineage(self, base):
        return f"{base} #2"

    def close(self):
        return None


def test_run_job_survives_title_timeout_disabling_finalization(tmp_path):
    """#138160: once the title write times out and latches the bounded proxy disabled, the
    lineage-title fallback raises; that must not escape run_job as an unhandled RuntimeError."""
    release = threading.Event()
    fake_db = TitleHangingStore(release)
    fake_db.db_path = tmp_path / "state.db"
    job = {"id": "cleanup-title-hang", "name": "test", "prompt": "hello"}

    try:
        with _owner_execution(fake_db, job), \
             patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("persistence_assembly.open_persistence", return_value=fake_db), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME), \
             patch("run_agent.AIAgent") as mock_agent_cls, \
             patch("cron.scheduler._cron_cleanup_timeout_seconds", return_value=0.02):
            mock_agent = MagicMock()
            mock_agent.run_conversation.return_value = {"final_response": "ok"}
            mock_agent_cls.return_value = mock_agent

            success, _output, final_response, error = run_job(job)

        assert fake_db.entered.wait(timeout=2.0)
        assert (success, final_response, error) == (True, "ok", None)
    finally:
        release.set()


def test_run_job_bounds_sessiondb_finalization(tmp_path):
    release = threading.Event()
    fake_db = HangingStore(release)
    fake_db.db_path = tmp_path / "state.db"
    job = {"id": "cleanup-sessiondb-hang", "name": "test", "prompt": "hello"}

    try:
        with _owner_execution(fake_db, job), \
             patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("persistence_assembly.open_persistence", return_value=fake_db), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME), \
             patch("run_agent.AIAgent") as mock_agent_cls, \
             patch("cron.scheduler._cron_cleanup_timeout_seconds", return_value=0.02):
            mock_agent = MagicMock()
            mock_agent.run_conversation.return_value = {"final_response": "ok"}
            mock_agent_cls.return_value = mock_agent

            started = time.monotonic()
            success, _output, final_response, error = run_job(job)
            elapsed = time.monotonic() - started

        assert fake_db.entered.wait(timeout=2.0)
        assert elapsed < 5.0
        assert success is True
        assert final_response == "ok"
        assert error is None
    finally:
        release.set()


def test_monitor_suppressed_tick_ends_owner_session_row(tmp_path):
    """Gateway-owned admissions commit the run's session row BEFORE run_job's gates run.

    A no-change monitor tick must end that pre-committed row (cron_suppressed); the old
    early return skipped finalization entirely, leaving one never-active, never-ended
    ``local-*`` row per suppressed tick (hundreds per day on a 5m monitor job).
    """
    fake_db = MagicMock()
    fake_db.db_path = tmp_path / "state.db"
    job = {"id": "vm-monitor", "name": "worker VM monitor", "prompt": "check",
           "monitor_script": "echo same"}
    outcome = SimpleNamespace(ok=True, changed=False, first_run=False, context_block=None, error=None)

    with _owner_execution(fake_db, job), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("persistence_assembly.open_persistence", return_value=fake_db), \
         patch("cron.monitor.check_monitor", return_value=outcome):
        success, _output, final_response, error = run_job(job)

    assert success is True
    assert error is None
    assert final_response == "[SILENT]"
    fake_db.sessions.end.assert_called_once_with("cleanup-session", "cron_suppressed")


def test_agent_teardown_is_bounded():
    release = threading.Event()
    agent = HangingAgent(release)

    try:
        started = time.monotonic()
        _teardown_cron_agent(agent, "cleanup-agent-hang", timeout_seconds=0.02)
        elapsed = time.monotonic() - started

        assert agent.entered.wait(timeout=2.0)
        assert elapsed < 5.0
    finally:
        release.set()


def test_detached_worker_teardown_waits_for_future():
    """A timed-out worker keeps its agent and store until its Future completes."""
    future = Future()
    fake_db = MagicMock()
    agent = MagicMock()

    with patch("cron.scheduler._finalize_cron_session") as finalize, \
         patch("cron.scheduler._teardown_cron_agent") as teardown_agent:
        assert defer_teardown_to_running_worker(
            future, fake_db, agent, "detached-worker", "detached worker", "cron_detached-worker") is True
        finalize.assert_not_called()
        teardown_agent.assert_not_called()

        future.set_result({"final_response": "late"})

        finalize.assert_called_once_with(fake_db, agent, "detached-worker", "detached worker",
                                         "cron_detached-worker", workdir=None)
        teardown_agent.assert_called_once_with(agent, "detached-worker")
    assert defer_teardown_to_running_worker(
        future, fake_db, agent, "detached-worker", "detached worker", "cron_detached-worker") is False


def test_detached_worker_teardown_forwards_failed_verdict():
    """#164927: a timed-out failed worker forwards failed=True to _finalize_cron_session."""
    future = Future()
    fake_db = MagicMock()
    agent = MagicMock()

    with patch("cron.scheduler._finalize_cron_session") as finalize, \
         patch("cron.scheduler._teardown_cron_agent") as teardown_agent:
        assert defer_teardown_to_running_worker(
            future, fake_db, agent, "detached-worker", "detached worker",
            "cron_detached-worker", failed=True) is True
        finalize.assert_not_called()
        teardown_agent.assert_not_called()

        future.set_result({"final_response": "late"})

        finalize.assert_called_once_with(
            fake_db, agent, "detached-worker", "detached worker",
            "cron_detached-worker", workdir=None, failed=True)
        teardown_agent.assert_called_once_with(agent, "detached-worker")


def test_timed_out_detached_worker_books_incomplete_in_sqlite(tmp_path, monkeypatch):
    """#164927 E2E: a timed-out run whose worker resolves later must book
    cron_incomplete_no_output even when the session row ends in an assistant message."""
    from concurrent.futures import ThreadPoolExecutor

    from gateway import session_cron
    from persistence.conversation.sessions import SessionLifecycleStatus
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.waiting import wait_until

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = storage_handle(tmp_path)
    sid = "detached-timeout-sqlite"
    seed_session(store, sid, "cron")
    seed_messages(
        store, sid,
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "⚠️ partial assistant output"},
    )
    assert store.sessions.lifecycle_statuses([sid])[sid] == SessionLifecycleStatus.COMPLETE

    owner = SimpleNamespace(persistence=store)
    job = {"id": "cleanup-detached-timeout", "name": "detached timeout", "prompt": "hello"}
    worker_started = threading.Event()
    release_worker = threading.Event()

    def _stuck_worker():
        worker_started.set()
        release_worker.wait(5.0)
        return {"completed": False, "failed": True, "final_response": "late"}

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        def _timed_out_watchdog(*_args, worker_state=None, **_kwargs):
            worker_state["future"] = pool.submit(_stuck_worker)
            assert worker_started.wait(2.0)
            raise TimeoutError("worker still running")

        token = session_cron._execution.set((owner, sid, job["id"], "detached-fire"))
        try:
            with patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
                 patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
                 patch("hermes_cli.env_loader.load_hermes_dotenv"), \
                 patch("hermes_cli.env_loader.reset_secret_source_cache"), \
                 patch("tools.mcp.manager.discover_mcp_tools", list), \
                 patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME), \
                 patch("run_agent.AIAgent") as mock_agent_cls, \
                 patch("cron.scheduler._run_agent_with_watchdog", side_effect=_timed_out_watchdog):
                mock_agent = MagicMock()
                mock_agent_cls.return_value = mock_agent
                success, _output, _final_response, error = run_job(job, execution_id="detached-fire")
        finally:
            session_cron._execution.reset(token)

        assert success is False
        assert error is not None and "worker still running" in error
        assert storage_handle(tmp_path).sessions.get(sid).end_reason is None

        release_worker.set()
        wait_until(
            lambda: storage_handle(tmp_path).sessions.get(sid).end_reason is not None,
            what="deferred cron session end_reason",
        )
        assert storage_handle(tmp_path).sessions.get(sid).end_reason == "cron_incomplete_no_output"
    finally:
        release_worker.set()
        pool.shutdown(wait=True)


def test_dispatch_guard_releases_after_sessiondb_finalization_hang(tmp_path):
    """A second scheduler tick can fire the same job after cleanup times out."""
    import cron.scheduler as sched

    release = threading.Event()
    fake_db = HangingStore(release)
    fake_db.db_path = tmp_path / "state.db"
    job = {
        "id": "cleanup-guard-hang",
        "name": "cleanup-guard-hang",
        "prompt": "hello",
        "schedule": "every 5m",
        "enabled": True,
        "next_run_at": "2020-01-01T00:00:00",
        "deliver": "local",
    }
    from cron import jobs

    def admitted(fired, **kwargs):
        with _owner_execution(fake_db, fired, kwargs.get("execution_id")):
            return run_job(fired, **kwargs)

    sched._parallel_pools.clear()
    sched._parallel_pool_max_workers.clear()
    sched._running_job_ids.clear()

    try:
        with jobs.use_cron_store(tmp_path), \
             patch("cron.scheduler_authority.run_canonical_job", side_effect=admitted), \
             patch("cron.scheduler_authority.reconcile_pending"), \
             patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("persistence_assembly.open_persistence", return_value=fake_db), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME), \
             patch("run_agent.AIAgent") as mock_agent_cls, \
             patch("cron.scheduler._cron_cleanup_timeout_seconds", return_value=0.02), \
             patch.object(sched, "get_due_jobs", return_value=[job]), \
             patch.object(sched, "claim_job_for_fire", return_value=True), \
             patch.object(sched, "save_job_output", return_value="/tmp/out"), \
             patch.object(sched, "mark_job_run"), \
             patch.object(sched, "_deliver_result", return_value=None):
            mock_agent = MagicMock()
            mock_agent.run_conversation.return_value = {"final_response": "ok"}
            mock_agent_cls.return_value = mock_agent

            assert sched.tick(verbose=False) == 1
            assert fake_db.entered.is_set()
            assert mock_agent.run_conversation.call_count == 1
            assert "cleanup-guard-hang" not in sched.get_running_job_ids()
            assert sched.tick(verbose=False) == 1
            assert mock_agent.run_conversation.call_count == 2
    finally:
        release.set()
        sched._running_job_ids.discard(sched._inflight_key("cleanup-guard-hang"))
        sched._shutdown_parallel_pool()


def test_title_timeout_leaves_one_finalizer_behind_the_outstanding_write(tmp_path, monkeypatch):
    """Review of #138160's fix: behind a timed-out title write, the real AIAgent's close() must
    not end the row itself ("agent_close" raced the write and won); the scheduler ends it with
    the cron outcome and releases the handle only after the outstanding write settles."""
    import run_agent
    from cron.scheduler import _finalize_cron_session
    from tests.fixtures.storage_seed import seed_session

    store = storage_handle(tmp_path)
    seed_session(store, "title-hang", "cron")
    events, release = [], threading.Event()
    real_set_title, real_end, real_close = store.sessions.set_title, store.sessions.end, store.close

    def blocked_set_title(session_id, title):
        release.wait(5)
        events.append("title")
        return real_set_title(session_id, title)

    monkeypatch.setattr(store.sessions, "set_title", blocked_set_title)
    monkeypatch.setattr(store.sessions, "end", lambda sid, reason: (events.append(reason), real_end(sid, reason))[1])
    monkeypatch.setattr(store, "close", lambda: (events.append("close"), real_close())[1])
    agent = run_agent.AIAgent(
        model="local-model", provider="custom", base_url="http://127.0.0.1:9/v1", api_key="x",
        quiet_mode=True, skip_context_files=True, skip_memory=True, platform="cron",
        session_id="title-hang", session_db=store, persistence=store)
    with patch("cron.scheduler._cron_cleanup_timeout_seconds", return_value=0.05):
        _finalize_cron_session(store, agent, "job-hang", "hang", "title-hang")
        _teardown_cron_agent(agent, "job-hang")
    release.set()
    deadline = time.monotonic() + 5
    while "close" not in events and time.monotonic() < deadline:
        time.sleep(0.02)
    assert events[:1] == ["title"], events  # nothing else wrote while the title write was blocked
    # The scheduler's own verdict for a row with no assistant reply, never "agent_close".
    assert events[-2:] == ["cron_incomplete_no_output", "close"], events
    assert storage_handle(tmp_path).sessions.get("title-hang").end_reason == "cron_incomplete_no_output"
