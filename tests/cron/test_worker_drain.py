"""Regression tests for the attempt-scoped cron worker drain signal (#125513).

A terminal executions.db row or the outer run's return value do not prove the
attempt's worker finished: a timed-out run hands teardown to the inner future
(``defer_teardown_to_running_worker``). The drain record must appear only
AFTER that deferred teardown completes, and stay queryable across processes.
"""

from __future__ import annotations

import json
import threading
from argparse import Namespace
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import MagicMock, patch

from cron import worker_drain
from cron.scheduler_detached_worker import defer_teardown_to_running_worker
from hermes_cli.cron import cron_command


_RUNTIME = {
    "api_key": "test-key",
    "base_url": "https://example.invalid/v1",
    "provider": "openrouter",
    "api_mode": "chat_completions",
}


def _drain_log(home: Path) -> Path:
    return home / "cron" / "worker-drains.jsonl"


def test_detached_worker_records_drain_only_after_future_completes(tmp_path, monkeypatch):
    """The issue's core case: outer run already failed (timeout), inner worker live.

    Drain stays unproven while the future runs, then flips to drained once the
    deferred teardown (finalize + agent teardown) has completed.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    future = Future()
    with patch("cron.scheduler._finalize_cron_session") as finalize, \
         patch("cron.scheduler._teardown_cron_agent") as teardown_agent:
        assert defer_teardown_to_running_worker(
            future, MagicMock(), MagicMock(), "drain-job", "drain job",
            "cron_drain-job_20260928", execution_id="exec-drain-1") is True

        # Outer run has terminalized (simulated); inner worker still live:
        # no drain record may exist — completion unproven.
        assert worker_drain.drain_status("exec-drain-1")["status"] == "unknown"

        future.set_result({"final_response": "late"})

        finalize.assert_called_once()
        teardown_agent.assert_called_once()
    status = worker_drain.drain_status("exec-drain-1")
    assert status["status"] == "drained"
    assert status["drained"] is True
    assert status["job_id"] == "drain-job"


def test_run_job_inline_teardown_records_drain(tmp_path, monkeypatch):
    """The non-deferred path: run_job's inline teardown emits the record."""
    from tests.cron.test_cleanup_timeout import HangingSessionDB

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    release = threading.Event()
    fake_db = HangingSessionDB(release)
    job = {"id": "drain-inline", "name": "test", "prompt": "hello"}

    try:
        with patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("hermes_state_registry.acquire", return_value=fake_db), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME), \
             patch("run_agent.AIAgent") as mock_agent_cls:
            mock_agent = MagicMock()
            mock_agent.run_conversation.return_value = {"final_response": "ok"}
            mock_agent_cls.return_value = mock_agent

            success, _output, final_response, error = __import__(
                "cron.scheduler", fromlist=["run_job"]).run_job(
                job, execution_id="exec-inline-1")

        assert success is True and error is None
        status = worker_drain.drain_status("exec-inline-1")
        assert status["status"] == "drained"
        assert status["job_id"] == "drain-inline"
        # Durable on disk, not just in-process (cross-restart query).
        rows = [json.loads(ln) for ln in _drain_log(tmp_path).read_text().splitlines()]
        assert any(r["execution_id"] == "exec-inline-1" for r in rows)
    finally:
        release.set()


def test_run_job_holder_teardown_emits_only_from_deferred_site(tmp_path, monkeypatch):
    """The run_one_job path: a holder list defers the teardown to the caller, so run_job's
    finally must stay SILENT — the agent's clients are still live when run_job returns, and
    emitting there reports 'drained' early AND logs a second record when the real teardown
    site emits (review blocker). Exactly one record, only after teardown."""
    from tests.cron.test_cleanup_timeout import HangingSessionDB

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    release = threading.Event()
    fake_db = HangingSessionDB(release)
    job = {"id": "drain-holder", "name": "test", "prompt": "hello"}
    holder: list = []
    events: list = []

    import cron.scheduler as scheduler_mod
    real_teardown = scheduler_mod._teardown_cron_agent

    def spy_teardown(agent, job_id, **kw):
        events.append(job_id)
        return real_teardown(agent, job_id, **kw)

    try:
        with patch("cron.scheduler._teardown_cron_agent", side_effect=spy_teardown), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("hermes_state_registry.acquire", return_value=fake_db), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME), \
             patch("run_agent.AIAgent") as mock_agent_cls:
            mock_agent = MagicMock()
            mock_agent.run_conversation.return_value = {"final_response": "ok"}
            mock_agent_cls.return_value = mock_agent

            success, _output, _final, error = scheduler_mod.run_job(
                job, defer_agent_teardown=holder, execution_id="exec-holder-1")

            assert success is True and error is None
            # Agent was handed back, NOT torn down, and no drain record may exist yet —
            # completion is unproven while delivery is still running.
            assert events == []
            assert holder and holder[0] is mock_agent
            assert worker_drain.drain_status("exec-holder-1")["status"] == "unknown"

            # Caller-side deferred teardown, exactly like run_one_job's _teardown_deferred:
            # tear the agents down, THEN emit once for this attempt.
            for deferred in holder:
                scheduler_mod._teardown_cron_agent(deferred, job["id"])
            worker_drain.record_drain("exec-holder-1", job_id=job["id"])

        assert events == ["drain-holder"]
        rows = [json.loads(ln) for ln in _drain_log(tmp_path).read_text().splitlines()]
        assert [r["execution_id"] for r in rows if r["execution_id"] == "exec-holder-1"] == ["exec-holder-1"]
    finally:
        release.set()


def test_detached_worker_teardown_timeout_keeps_drain_unknown(tmp_path, monkeypatch):
    """A teardown that does not confirm (timeout/raise -> False) must NOT emit the
    drain signal: the deploy gate keeps reading the attempt as unproven."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    future = Future()
    with patch("cron.scheduler._finalize_cron_session"), \
         patch("cron.scheduler._teardown_cron_agent", return_value=False) as teardown_agent:
        assert defer_teardown_to_running_worker(
            future, MagicMock(), MagicMock(), "drain-timeout-job", "drain timeout job",
            "cron_drain-timeout-job_20260928", execution_id="exec-drain-timeout") is True

        future.set_result({"final_response": "late"})

        teardown_agent.assert_called_once()
    assert worker_drain.drain_status("exec-drain-timeout")["status"] == "unknown"
    assert worker_drain.drain_status("exec-drain-timeout")["drained"] is False


def test_deferred_callback_records_under_the_owning_profile_home(tmp_path, monkeypatch):
    """The Future callback does not inherit the scheduler's profile context: the drain
    record must land in the home captured at registration time, not the one active
    when the callback finally runs."""
    import cron.scheduler as scheduler_mod

    home_a = tmp_path / "a"
    home_b = tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    # Pin the module override to None so _get_hermes_home() resolves HERMES_HOME env
    # at call time — exactly what the scheduler thread sees in production.
    monkeypatch.setattr(scheduler_mod, "_hermes_home", None)
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    future = Future()
    with patch("cron.scheduler._finalize_cron_session"), \
         patch("cron.scheduler._teardown_cron_agent", return_value=True):
        assert defer_teardown_to_running_worker(
            future, MagicMock(), MagicMock(), "profile-job", "profile job",
            "cron_profile-job_20260928", execution_id="exec-profile-home") is True

        # Profile switched before the worker finished: the callback must still
        # record under the OWNER's home (a), never the now-active one (b).
        monkeypatch.setenv("HERMES_HOME", str(home_b))
        future.set_result({"final_response": "late"})

    assert _drain_log(home_a).exists()
    rows = [json.loads(ln) for ln in _drain_log(home_a).read_text().splitlines()]
    assert [r["execution_id"] for r in rows] == ["exec-profile-home"]
    assert not _drain_log(home_b).exists()
    # The owner's home is queryable explicitly; the ambient home stays unknown.
    assert worker_drain.drain_status("exec-profile-home", home=home_a)["status"] == "drained"
    assert worker_drain.drain_status("exec-profile-home", home=home_b)["status"] == "unknown"


def test_prune_keeps_concurrent_appends(tmp_path, monkeypatch):
    """Prune's rewrite must not drop the record appended in the same locked step."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(worker_drain, "_PRUNE_BEYOND", 5)
    monkeypatch.setattr(worker_drain, "_PRUNE_KEEP", 2)

    for i in range(5):
        worker_drain.record_drain(f"exec-old-{i}", job_id="prune-job")
    assert len(_drain_log(tmp_path).read_text().splitlines()) == 5  # at bound: no prune

    worker_drain.record_drain("exec-new", job_id="prune-job")

    text = _drain_log(tmp_path).read_text()
    assert text.endswith("\n")
    lines = text.splitlines()
    assert len(lines) == worker_drain._PRUNE_KEEP
    rows = [json.loads(ln) for ln in lines]  # every kept line is valid JSON
    assert [r["execution_id"] for r in rows] == ["exec-old-4", "exec-new"]
    assert worker_drain.drain_status("exec-new")["status"] == "drained"
    assert worker_drain.drain_status("exec-old-0")["status"] == "unknown"  # pruned away


def test_concurrent_record_drain_never_corrupts_log(tmp_path, monkeypatch):
    """Two threads appending under the lock leave 40 distinct, parseable lines."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(worker_drain, "_PRUNE_BEYOND", 10 ** 6)
    monkeypatch.setattr(worker_drain, "_PRUNE_KEEP", 10 ** 6)

    barrier = threading.Barrier(2)

    def _emit(prefix: str) -> None:
        barrier.wait()
        for i in range(20):
            worker_drain.record_drain(f"{prefix}-{i}", job_id="race-job")

    threads = [threading.Thread(target=_emit, args=(f"exec-t{t}",)) for t in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    text = _drain_log(tmp_path).read_text()
    assert text.endswith("\n")
    lines = text.splitlines()
    assert len(lines) == 40
    ids = {json.loads(ln)["execution_id"] for ln in lines}
    assert len(ids) == 40


def test_record_drain_if_confirmed_gate(tmp_path, monkeypatch):
    """The deferred-site decision helper: record only for owned AND confirmed teardown."""
    import cron.scheduler as scheduler_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # Empty holder: this site owns nothing (live Future/gateway owns teardown).
    scheduler_mod._record_drain_if_confirmed("exec-gate-1", "gate-job", [])
    # Any teardown that did not confirm keeps the drain unproven.
    scheduler_mod._record_drain_if_confirmed("exec-gate-1", "gate-job", [False])
    assert worker_drain.drain_status("exec-gate-1")["status"] == "unknown"

    # Owned and fully confirmed teardown emits exactly the attempt's record.
    scheduler_mod._record_drain_if_confirmed("exec-gate-1", "gate-job", [True])
    status = worker_drain.drain_status("exec-gate-1")
    assert status["status"] == "drained"
    assert status["job_id"] == "gate-job"


def test_unknown_ids_and_missing_log_read_as_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # No log file at all (fresh home / pre-signal install).
    assert worker_drain.drain_status("never-recorded")["status"] == "unknown"
    assert worker_drain.drain_status("")["status"] == "unknown"
    # Corrupted trailing line must not break the scan.
    _drain_log(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    _drain_log(tmp_path).write_text("not json\n", encoding="utf-8")
    assert worker_drain.drain_status("still-unknown")["status"] == "unknown"


def test_cli_drain_exit_codes(tmp_path, monkeypatch, capsys):
    """`hermes cron drain` maps drained -> 0, unknown -> 1 (the deploy gate)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    worker_drain.record_drain("exec-cli-1", job_id="cli-job")
    rc = cron_command(Namespace(cron_command="drain", target="exec-cli-1", json=True))
    out = capsys.readouterr().out
    assert rc == 0
    assert json.loads(out)["drained"] is True
    rc = cron_command(Namespace(cron_command="drain", target="missing-id", json=True))
    assert rc == 1
    assert json.loads(capsys.readouterr().out)["drained"] is False


def _seed_execution(job_id: str, execution_id: str, status: str) -> None:
    from cron.executions import create_execution
    row = create_execution(job_id, source="direct")
    # create_execution minted its own id; rewrite it so the test names the id.
    import sqlite3
    from cron import executions as ex
    with ex._transaction() as conn:
        conn.execute("UPDATE executions SET id=?, status=? WHERE id=?", (execution_id, status, row["id"]))


def test_job_id_lookup_requires_every_outstanding_attempt(tmp_path, monkeypatch):
    """A job id is a whole-job gate: an older, still-running attempt without a
    teardown record keeps the job unproven even when the newest attempt drained
    (the newest attempt can finish while an older timed-out worker is live)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_execution("job-q", "exec-new", "completed")
    _seed_execution("job-q", "exec-old", "running")
    worker_drain.record_drain("exec-new", job_id="job-q")

    status = worker_drain.query_drain("job-q")
    assert status["target"] == "job-q"
    assert status["outstanding_attempts"] == 1
    assert status["checked_attempts"] == 1
    assert status["drained_attempts"] == 0
    assert status["status"] == "unknown" and status["drained"] is False

    worker_drain.record_drain("exec-old", job_id="job-q")
    status = worker_drain.query_drain("job-q")
    assert status["outstanding_attempts"] == 1
    assert status["drained_attempts"] == 1
    assert status["status"] == "drained" and status["drained"] is True


def test_job_id_lookup_quiescent_when_nothing_outstanding(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_execution("job-q2", "exec-only", "completed")
    assert worker_drain.query_drain("job-q2")["status"] == "unknown"
    worker_drain.record_drain("exec-only", job_id="job-q2")
    status = worker_drain.query_drain("job-q2")
    assert status["status"] == "drained"
    assert status["outstanding_attempts"] == 0
    assert status["checked_attempts"] == 1 and status["drained_attempts"] == 1


def test_cli_drain_reports_whole_job_scope(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_execution("job-q3", "exec-new", "completed")
    _seed_execution("job-q3", "exec-old", "running")
    worker_drain.record_drain("exec-new", job_id="job-q3")
    rc = cron_command(Namespace(cron_command="drain", target="job-q3", json=False))
    out = capsys.readouterr().out
    assert rc == 1
    assert "1 outstanding attempt(s)" in out and "0/1" in out
    worker_drain.record_drain("exec-old", job_id="job-q3")
    rc = cron_command(Namespace(cron_command="drain", target="job-q3", json=False))
    out = capsys.readouterr().out
    assert rc == 0
    assert "1/1 outstanding attempts drained" in out
