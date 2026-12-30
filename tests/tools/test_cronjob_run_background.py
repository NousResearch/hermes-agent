"""Tests for cronjob action='run' background dispatch.

A manual `cronjob(action='run')` used to execute the job synchronously on the
calling agent's tool thread — a full agent run (minutes to hours) inside ONE
tool call, uninterruptible and serial. It now dispatches through the async
delegation registry (same rail as delegate_task background mode): the tool
returns immediately with a handle and the run's outcome re-enters the
conversation as a type='async_delegation' completion event.

Sync fallbacks preserved:
  - no routable session (direct Python callers, `hermes cron run`)
  - async delivery unsupported (one-shot runners, cron child sessions)
  - dispatch pool at capacity (claim already taken — must not strand it)
"""
import asyncio
import json
import threading
import time
from unittest.mock import patch

import pytest

from tests.waiting import wait_until

from tools.cronjob_tools import (
    _try_dispatch_background_run,
    cronjob,
)

_JOB = {"id": "job-bg-1", "name": "bg run", "prompt": "hi",
        "schedule": {"kind": "cron", "expr": "0 9 * * *"}}

def _job(job_id):
    """Per-test job dict with a UNIQUE id.

    Background workers outlive their test (daemon executor) and hold the id
    in the scheduler's shared running set until the run finishes; reusing one
    id across tests makes the in-flight dedupe guard see a phantom
    'already running' from a previous test's straggler worker.
    """
    return {"id": job_id, "name": f"bg run {job_id}", "prompt": "hi",
            "schedule": {"kind": "cron", "expr": "0 9 * * *"}}

def _take_completion(delegation_id):
    """Wait for, and consume, *delegation_id*'s completion event.

    The queue is process-wide: an event a test leaves behind is read by the next
    file's ``completion_queue.empty()`` checks in a pooled worker. Other tests'
    events are put back.
    """
    from terminal_backends.process_registry import process_registry

    def _ours():
        try:
            evt = process_registry.completion_queue.get_nowait()
        except Exception:
            return None
        if evt.get("delegation_id") == delegation_id:
            return evt
        process_registry.completion_queue.put(evt)
        return None

    return wait_until(_ours, timeout=10, what=f"completion event for {delegation_id}")

def _bound_session_key(key="agent:main:telegram:dm:123"):
    """Context manager binding the approval session key contextvar."""
    import contextlib

    from approval.context import _approval_session_key

    @contextlib.contextmanager
    def _cm():
        token = _approval_session_key.set(key)
        try:
            yield
        finally:
            _approval_session_key.reset(token)

    return _cm()

class TestBackgroundDispatch:
    def test_dispatches_and_returns_handle_immediately(self):
        """With a routable session, run claims sync then dispatches async."""
        run_started = threading.Event()
        run_release = threading.Event()

        def slow_run_one_job(job, **kw):
            run_started.set()
            assert run_release.wait(timeout=5.0)
            return True

        with _bound_session_key():
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("cron.scheduler.run_one_job", side_effect=slow_run_one_job), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _try_dispatch_background_run(_job('job-bg-01'))
                # Everything below stays inside the patches: the daemon worker imports
                # run_one_job / get_job when it starts, possibly after this returns.
                try:
                    # Returned BEFORE the job finished — that's the whole point.
                    assert res is not None
                    assert res["claimed"] is True
                    assert res["dispatched"] is True
                    assert res["delegation_id"]
                    # The job actually starts on the daemon executor.
                    assert run_started.wait(timeout=5.0), "job never started in background"
                finally:
                    run_release.set()
                _take_completion(res["delegation_id"])

    def test_completion_event_reaches_shared_queue(self):
        """The finished run pushes a type='async_delegation' event carrying
        the job outcome onto process_registry.completion_queue."""
        import time

        from terminal_backends.process_registry import process_registry

        # The runner executes on a daemon thread — the patches must stay
        # active until the completion event lands, so poll INSIDE the blocks.
        with _bound_session_key("agent:main:telegram:dm:777"):
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("cron.scheduler.run_one_job", return_value=True), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None,
                                     "next_run_at": "2026-08-07T09:00:00"}), \
                 patch("tools.cronjob_tools._latest_job_output_excerpt",
                       return_value="LOCAL JOB PAYLOAD"):
                res = _try_dispatch_background_run(_job('job-bg-02'))
                assert res["dispatched"] is True

                found = None
                for _ in range(100):
                    try:
                        evt = process_registry.completion_queue.get_nowait()
                    except Exception:
                        time.sleep(0.05)
                        continue
                    if (evt.get("type") == "async_delegation"
                            and evt.get("delegation_id") == res["delegation_id"]):
                        found = evt
                        break
                    process_registry.completion_queue.put(evt)
                    time.sleep(0.05)
        assert found is not None, "completion event never reached the queue"
        assert found["session_key"] == "agent:main:telegram:dm:777"
        assert found["status"] == "completed"
        assert "bg run" in (found.get("summary") or "")
        assert "LOCAL JOB PAYLOAD" in found["summary"]

    @pytest.mark.parametrize("delivery_error, reached_none, echoed", [
        (None, None, False), ("chat not found", True, True),
        ("telegram:-100999:7 failed; 1 attachment dropped", None, False)])
    def test_external_delivery_echoes_job_output_only_when_no_target_got_it(
            self, delivery_error, reached_none, echoed):
        """A delivery that failed everywhere reached nobody, so its output stays in the completion
        the agent relays; a delivered or partly delivered one is not copied into the invoking
        session (it already reached a chat)."""
        from tools.cronjob_tools import _manual_run_completion

        refreshed = {"last_status": "ok", "last_delivery_error": delivery_error,
                     "last_delivery_reached_none": reached_none, "last_delivery_reached_none_execution_id": "run1"}
        with patch("tools.cronjob_tools.get_job", return_value=refreshed), \
             patch("tools.cronjob_tools._latest_job_output_excerpt", return_value="THE REPORT"):
            out = _manual_run_completion(
                {"success": True}, "j1", "nightly", "telegram:-100999", time.time(), "run1")
        assert ("THE REPORT" in out["summary"]) is echoed

    def test_external_delivery_completion_does_not_echo_job_output(self):
        """A manual run's completion returns to the invoking session, which may
        be unrelated to the job's explicit destination. Once the scheduler has
        delivered externally, the completion must report status without copying
        the payload into that other session.
        """
        from terminal_backends.process_registry import process_registry

        job = {
            **_job("job-bg-explicit-target"),
            "deliver": "telegram:170829464:539316",
        }
        with _bound_session_key("agent:main:telegram:dm:170829464:581299"):
            with patch(
                "tools.cronjob_tools.claim_job_for_fire",
                return_value={**job, "fire_claim": {"by": "bg-owner"}},
            ), patch(
                "cron.scheduler.run_one_job", return_value=True
            ), patch(
                "tools.cronjob_tools.get_job",
                return_value={"last_status": "ok", "last_error": None},
            ), patch(
                "tools.cronjob_tools._latest_job_output_excerpt",
                return_value="PAYLOAD FOR THREAD 539316",
            ):
                res = _try_dispatch_background_run(job)
                assert res["dispatched"] is True

                def _ours():
                    try:
                        evt = process_registry.completion_queue.get_nowait()
                    except Exception:
                        return None
                    if evt.get("delegation_id") == res["delegation_id"]:
                        return evt
                    process_registry.completion_queue.put(evt)
                    return None

                found = wait_until(_ours, timeout=10, what="the manual-run completion event")

        assert found["session_key"].endswith(":581299")
        assert "Delivery target: telegram:170829464:539316" in found["summary"]
        assert "PAYLOAD FOR THREAD 539316" not in found["summary"]

    def test_failed_run_reports_error_status_in_event(self):
        import time

        from terminal_backends.process_registry import process_registry

        with _bound_session_key("agent:main:telegram:dm:778"):
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("cron.scheduler.run_one_job", return_value=True), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "error",
                                     "last_error": "provider exploded"}):
                res = _try_dispatch_background_run(_job('job-bg-03'))
                assert res["dispatched"] is True

                found = None
                for _ in range(100):
                    try:
                        evt = process_registry.completion_queue.get_nowait()
                    except Exception:
                        time.sleep(0.05)
                        continue
                    if evt.get("delegation_id") == res["delegation_id"]:
                        found = evt
                        break
                    process_registry.completion_queue.put(evt)
                    time.sleep(0.05)
        assert found is not None
        assert found["status"] == "error"
        assert "provider exploded" in (found.get("error") or "")

    def test_claim_lost_reports_immediately_without_dispatch(self):
        """Paused/already-firing jobs report in the tool response, not as a
        delayed completion event."""
        with _bound_session_key():
            with patch("tools.cronjob_tools.claim_job_for_fire", return_value=False), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={**_JOB, "enabled": False}), \
                 patch("agent.subagents.background.dispatch_async_delegation") as m_disp:
                res = _try_dispatch_background_run(_job('job-bg-04'))
        assert res["claimed"] is False
        assert "paused/disabled" in res["error"]
        m_disp.assert_not_called()

class TestSyncFallbacks:
    def test_no_session_key_falls_back_to_sync(self):
        """Direct Python callers (no agent session) keep the sync path."""
        res = _try_dispatch_background_run(_job('job-bg-05'))
        assert res is None

    def test_async_delivery_unsupported_falls_back_to_sync(self):
        """One-shot runtimes (hermes -z, cron child, Kanban) keep sync."""
        with _bound_session_key():
            with patch("gateway.session_context.async_delivery_supported",
                       return_value=False):
                res = _try_dispatch_background_run(_job('job-bg-06'))
        assert res is None

    def test_pool_at_capacity_runs_inline(self):
        """A rejected dispatch must not strand the already-taken claim."""
        with _bound_session_key():
            with patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("agent.subagents.background.dispatch_async_delegation",
                       return_value={"status": "rejected", "error": "capacity"}), \
                 patch("cron.scheduler.run_one_job", return_value=True) as m_run, \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"last_status": "ok", "last_error": None}):
                res = _try_dispatch_background_run(_job('job-bg-07'))
        assert res["dispatched"] is False
        assert res["success"] is True
        m_run.assert_called_once()   # ran inline on this thread
        assert m_run.call_args.args[0]["fire_claim"]["by"] == "bg-owner"

class TestInFlightDedupe:
    """Manual runs must not double-fire a job that is already mid-run
    (salvaged from #53395 by @izumi0uu): the fire claim's 300s TTL is
    routinely outlived by real jobs, so the claim alone can't prevent it."""

    def test_run_claimed_job_skips_when_already_running(self):
        """The authoritative guard: _run_claimed_job refuses to fire a job
        whose id is already registered in the scheduler running set."""
        from cron import scheduler as sched
        from tools.cronjob_tools import _run_claimed_job

        assert sched.try_register_running_job("job-bg-08")   # simulate ticker mid-run
        try:
            with patch("cron.scheduler.run_one_job") as m_run:
                res = _run_claimed_job(_job('job-bg-08'))
            assert res["success"] is False
            assert "already running" in res["error"]
            m_run.assert_not_called()
        finally:
            sched.release_running_job("job-bg-08")

    def test_run_claimed_job_registers_and_releases(self):
        """A normal run holds the registration for run_one_job's duration and
        releases it after — visible to get_running_job_ids mid-run."""
        from cron import scheduler as sched
        from tools.cronjob_tools import _run_claimed_job

        seen_during_run = {}

        def probe_run(job, **kw):
            seen_during_run["registered"] = "job-bg-09" in sched.get_running_job_ids()
            return True

        with patch("cron.scheduler.run_one_job", side_effect=probe_run), \
             patch("tools.cronjob_tools.get_job",
                   return_value={"last_status": "ok", "last_error": None}):
            res = _run_claimed_job(_job('job-bg-09'))

        assert res["success"] is True
        assert seen_during_run["registered"] is True
        assert "job-bg-09" not in sched.get_running_job_ids()   # released after

    def test_run_claimed_job_reports_exact_unknown_execution_not_stale_success(self):
        from tools.cronjob_tools import _run_claimed_job

        def probe_run(job, **_kwargs):
            job["execution_id"] = "exec-unknown"
            return True

        with patch("cron.scheduler.run_one_job", side_effect=probe_run), \
             patch("cron.executions.get_execution", return_value={
                 "id": "exec-unknown",
                 "status": "unknown",
                 "error": "worker owner exited",
             }), \
             patch("tools.cronjob_tools.get_job", return_value={
                 "last_status": "ok",
                 "last_error": None,
             }):
            res = _run_claimed_job(_job("job-bg-unknown"))

        assert res["success"] is False
        assert res["error"] == "worker owner exited"

    def test_run_claimed_job_is_safe_inside_running_event_loop(self):
        """Manual tool dispatch can run on an async host's event-loop thread."""
        from tools.cronjob_tools import _run_claimed_job

        def loop_sensitive_run(job, **_kwargs):
            async def finish():
                job["execution_id"] = "exec-loop-safe"
                return True

            coro = finish()
            try:
                return asyncio.run(coro)
            except Exception:
                coro.close()
                raise

        async def invoke():
            with patch("cron.scheduler.run_one_job", side_effect=loop_sensitive_run), \
                 patch("cron.executions.get_execution", return_value={
                     "id": "exec-loop-safe",
                     "status": "completed",
                     "error": None,
                 }), \
                 patch("tools.cronjob_tools.get_job", return_value={
                     "last_status": "ok",
                     "last_error": None,
                 }):
                return _run_claimed_job(_job("job-bg-loop-safe"))

        result = asyncio.run(invoke())

        assert result["success"] is True

    def test_background_dispatch_reports_running_job_immediately(self):
        """The dispatch path pre-checks the running set so a mid-run job
        reports in the tool response, not as a delayed completion event."""
        from cron import scheduler as sched

        assert sched.try_register_running_job("job-bg-10")
        try:
            with _bound_session_key():
                with patch("tools.cronjob_tools.claim_job_for_fire") as m_claim, \
                     patch("agent.subagents.background.dispatch_async_delegation") as m_disp:
                    res = _try_dispatch_background_run(_job('job-bg-10'))
            assert res["claimed"] is False
            assert "already running" in res["error"]
            m_claim.assert_not_called()   # no claim consumed for a skipped run
            m_disp.assert_not_called()
        finally:
            sched.release_running_job("job-bg-10")

class TestCronjobRunToolIntegration:
    def test_run_action_returns_background_note(self):
        """cronjob(action='run') surfaces the handle + do-not-wait note."""
        with _bound_session_key():
            with patch("tools.cronjob_tools.resolve_job_ref", return_value=_job('job-bg-12')), \
                 patch("tools.cronjob_tools.claim_job_for_fire", side_effect=lambda jid, **kw: {**_job(jid), "fire_claim": {"by": "bg-owner"}}), \
                 patch("cron.scheduler.run_one_job", return_value=True), \
                 patch("tools.cronjob_tools.get_job",
                       return_value={"id": "job-bg-12", "name": "bg run",
                                     "last_status": "ok", "last_error": None}):
                out = json.loads(cronjob(action="run", job_id="job-bg-12"))
                # The background run must finish under these patches, not the real scheduler's.
                _take_completion(out["job"]["delegation_id"])

        assert out["success"] is True
        assert out["job"]["executed"] is True
        assert out["job"]["execution_mode"] == "background"
        assert out["job"]["delegation_id"]
