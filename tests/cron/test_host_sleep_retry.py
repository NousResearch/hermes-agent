"""Retry-after-wake for cron agent jobs interrupted by host sleep.

Contract (cron/unreachable_retry.py): when the host sleeps during an in-flight model wait and
the turn is interrupted on wake (``session_turn_lease_lost``), the failed recurring agent job
is re-run on a bounded 1/5/15-minute ladder instead of waiting a full period. Pre-run-script,
monitor, manual and extra-fire jobs keep the existing no-retry guard. Local-only script jobs
run in no-agent mode and never enter this path.
"""

from datetime import UTC, datetime, timedelta

import pytest

import cron.scheduler as sched
from cron import unreachable_retry as ur
from cron.jobs import create_job, get_job, mark_job_run
from cron.scheduler_bookkeeping import finish_completed_run

_WAKE_ERROR = (
    "Operation interrupted: waiting for model response (927.1s elapsed). "
    "interrupted_during_api_call(session_turn_lease_lost)"
)
_WAKE_RESULT = {
    "failed": True,
    "completed": False,
    "error": _WAKE_ERROR,
    "final_response": _WAKE_ERROR,
    "turn_exit_reason": "interrupted_during_api_call(session_turn_lease_lost)",
}


@pytest.fixture
def tmp_cron_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_host_sleep_interruption_requires_sleep_and_wake_interrupt():
    exc = RuntimeError(_WAKE_ERROR)
    assert ur.is_host_sleep_interruption(exc, _WAKE_RESULT, 900.0) is True
    assert ur.is_host_sleep_interruption(exc, {}, 900.0) is True
    assert ur.is_host_sleep_interruption(RuntimeError("HTTP 500"), {}, 900.0) is False
    # The turn-exit reason alone is enough when the finalizer raised only the generic message.
    generic = RuntimeError("Operation interrupted: waiting for model response (927.1s elapsed).")
    assert ur.is_host_sleep_interruption(generic, _WAKE_RESULT, 900.0) is True
    # A plain user stop or another interruption during a nap is not a host-sleep failure.
    assert ur.is_host_sleep_interruption(generic, {}, 900.0) is False
    assert ur.is_host_sleep_interruption(
        generic, {"turn_exit_reason": "interrupted_during_api_call", "interrupt_message": "Stop"}, 900.0
    ) is False
    # Sleep too short (clock noise / display blink): not a suspend.
    assert ur.is_host_sleep_interruption(exc, _WAKE_RESULT, 10.0) is False
    # A wake interrupt with no sleep measured is not classified here.
    assert ur.is_host_sleep_interruption(exc, _WAKE_RESULT, 0.0) is False


def test_flag_host_sleep_flags_agent_job_and_rejects_script_without_capture():
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True
    assert ur.flag_transient_retry_failure(
        {"id": "scripted", "script": "collect.sh"}, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0
    ) is None


def test_host_sleep_failure_is_rerun_on_a_short_bounded_ladder(tmp_cron_home, monkeypatch):
    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    job_id = create_job("daily brief", "every 24h")["id"]
    now = datetime.now(UTC)

    for attempt, delay in enumerate((*ur.HOST_SLEEP_RETRY_DELAYS_SECONDS, None), start=1):
        run = dict(get_job(job_id), _host_sleep=True)
        assert finish_completed_run(
            sched._RunDelivery(job=run, success=False, error=_WAKE_ERROR),
            None, f"exec-host-sleep-{attempt}")
        stored = get_job(job_id)
        until_next = datetime.fromisoformat(stored["next_run_at"]) - now
        if delay is None:
            assert stored.get(ur.STATE_KEY) is None
            assert until_next > timedelta(hours=1)
        else:
            assert stored[ur.STATE_KEY]["cause"] == ur.HOST_SLEEP_CAUSE
            assert timedelta(0) < until_next <= timedelta(seconds=delay + 120)

    # A normal failure after the ladder resets state and stays on the schedule.
    assert mark_job_run(job_id, False, "agent error")
    assert get_job(job_id).get(ur.STATE_KEY) is None


def test_will_retry_holds_the_failure_notice_when_rerun_is_pending(tmp_cron_home):
    job_id = create_job("daily brief", "every 24h")["id"]
    job = dict(get_job(job_id), _host_sleep=True)
    assert finish_completed_run(
        sched._RunDelivery(job=job, success=False, error=_WAKE_ERROR),
        None, "exec-hold-notice")
    assert ur.will_retry(get_job(job_id)) is True


def test_flag_host_sleep_script_requires_captured_output():
    job = {"id": "scripted", "script": "collect.sh", "_prerun_script_result": (True, "DIFF")}
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True
    assert job["_host_sleep_prerun_script"] == (True, "DIFF")

    for extra in ({"monitor_script": "watch.sh"}, {"monitor_url": "https://example.test"},
                  {"manual_run_prompt": "one fire"},
                  {"fire_claim": {"by": "manual", "extra_slot": "2026-12-24T20:00:00+00:00"}}):
        blocked = dict(job, **extra)
        blocked.pop("_host_sleep_prerun_script", None)
        assert ur.flag_transient_retry_failure(
            blocked, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) is None


def test_script_job_host_sleep_retry_reuses_saved_output(tmp_cron_home, monkeypatch):
    from cron.occurrences import scheduled_instant

    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    job_id = create_job("OpenNX monitor", "every 24h", script="watch-openNX.sh")["id"]
    script_runs = []
    monkeypatch.setattr(
        sched, "_run_job_script_with_claim_heartbeat",
        lambda *_a, **_kw: script_runs.append(1) or (True, "CHANGES: opennx died"))

    job = get_job(job_id)
    early, prompt = sched._prepare_job_prompt(job, job_id, "OpenNX monitor", None, None)
    assert early is None and "CHANGES: opennx died" in prompt
    assert script_runs == [1]
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert finish_completed_run(
        sched._RunDelivery(job=job, success=False, error=_WAKE_ERROR), None, "exec-script-1")

    stored = get_job(job_id)
    assert stored[ur.STATE_KEY]["cause"] == ur.HOST_SLEEP_CAUSE
    assert ur._retry_script_path(job_id).exists()
    # Only the parked retry instant may reuse the saved output.
    assert ur.load_retry_prerun_script(stored) is None

    # The retry fire reuses the captured output; the script must not run again.
    retry_job = dict(stored, _scheduled_instant=scheduled_instant(stored["next_run_at"]))
    monkeypatch.setattr(
        sched, "_run_job_script_with_claim_heartbeat",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("script reran on retry")))
    early, prompt = sched._prepare_job_prompt(retry_job, job_id, "OpenNX monitor", None, None)
    assert early is None and "CHANGES: opennx died" in prompt
    assert retry_job["_prerun_script_result"] == (True, "CHANGES: opennx died")

    # A second wake interruption keeps the same output for the next rung; success clears it.
    assert ur.flag_transient_retry_failure(
        retry_job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert finish_completed_run(
        sched._RunDelivery(job=retry_job, success=False, error=_WAKE_ERROR), None, "exec-script-2")
    stored = get_job(job_id)
    assert stored[ur.STATE_KEY]["attempt"] == 2
    second_retry = dict(stored, _scheduled_instant=scheduled_instant(stored["next_run_at"]))
    assert ur.load_retry_prerun_script(second_retry) == (True, "CHANGES: opennx died")

    assert finish_completed_run(
        sched._RunDelivery(job=second_retry, success=True, error=None), None, "exec-script-3")
    assert get_job(job_id).get(ur.STATE_KEY) is None
    assert not ur._retry_script_path(job_id).exists()

    # Editing the script invalidates saved output, so the run executes the new script.
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert finish_completed_run(
        sched._RunDelivery(job=job, success=False, error=_WAKE_ERROR), None, "exec-script-4")
    stored = get_job(job_id)
    edited = dict(stored, script="watch-openNX-v2.sh",
                  _scheduled_instant=scheduled_instant(stored["next_run_at"]))
    assert ur.load_retry_prerun_script(edited) is None
    ran_v2 = []
    monkeypatch.setattr(
        sched, "_run_job_script_with_claim_heartbeat",
        lambda *_a, **_kw: ran_v2.append(1) or (True, "CHANGES: v2"))
    early, prompt = sched._prepare_job_prompt(edited, job_id, "OpenNX monitor", None, None)
    assert early is None and "CHANGES: v2" in prompt and ran_v2 == [1]
    assert finish_completed_run(
        sched._RunDelivery(job=edited, success=True, error=None), None, "exec-script-5")


def test_host_sleep_script_retry_is_skipped_when_output_cannot_be_saved(tmp_cron_home, monkeypatch):
    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    job_id = create_job("OpenNX monitor", "every 24h", script="watch-openNX.sh")["id"]
    job = get_job(job_id)
    job["_prerun_script_result"] = (True, "CHANGES: opennx died")
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    monkeypatch.setattr(ur, "save_retry_prerun_script", lambda *_a, **_kw: False)

    assert finish_completed_run(
        sched._RunDelivery(job=job, success=False, error=_WAKE_ERROR), None, "exec-save-fail")
    stored = get_job(job_id)
    assert stored.get(ur.STATE_KEY) is None
    assert datetime.fromisoformat(stored["next_run_at"]) - datetime.now(UTC) > timedelta(hours=1)
    assert not ur._retry_script_path(job_id).exists()
