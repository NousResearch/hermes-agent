"""Retry-after-wake for cron agent jobs interrupted by host sleep.

Contract (cron/unreachable_retry.py): when the host sleeps during an in-flight model wait and
the turn is interrupted on wake (``session_turn_lease_lost``), the failed recurring agent job
is re-run on a bounded 1/5/15-minute ladder instead of waiting a full period, but only when
the turn is proven to have run no tool call. Pre-run-script (when its output was preserved),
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
    # A plain user stop or another explicit interruption during a nap is not host sleep.
    assert ur.is_host_sleep_interruption(
        generic, {"turn_exit_reason": "interrupted_during_api_call", "interrupt_message": "Stop"}, 900.0
    ) is False
    assert ur.is_host_sleep_interruption(generic, {"turn_exit_reason": "interrupted_by_user"}, 900.0) is False
    assert ur.is_host_sleep_interruption(
        generic, {"turn_exit_reason": "interrupted_during_api_call(cron_inactivity_watchdog)"}, 900.0
    ) is False
    assert ur.is_host_sleep_interruption(
        generic, {"interrupt_message": "Cron run stopped: cancelled on request (hermes cron cancel)"}, 900.0
    ) is False
    # Sleep too short (clock noise / display blink): not a suspend.
    assert ur.is_host_sleep_interruption(generic, {}, 10.0) is False
    # A wake interrupt with no sleep measured is not classified here.
    assert ur.is_host_sleep_interruption(exc, _WAKE_RESULT, 0.0) is False


@pytest.mark.parametrize("failure", [
    # Real wake message shapes: timeouts, DNS failures, and connection resets.
    TimeoutError("The read operation timed out"),
    RuntimeError("ReadTimeout: timed out"),
    RuntimeError("Request timed out waiting for the provider to respond"),
    RuntimeError("[Errno 8] nodename nor servname provided, or not known"),
    OSError("[Errno -3] Temporary failure in name resolution"),
    ConnectionResetError("[WinError 10054] An existing connection was forcibly closed by the remote host"),
    RuntimeError("httpx.RemoteProtocolError: peer closed connection without sending complete message body"),
    RuntimeError("Hermes can't reach the model provider. You may be offline. Check your internet connection and try again."),
])
def test_host_sleep_detects_timeout_dns_and_connection_reset_wake_failures(failure):
    result = {"failed": True, "error": str(failure)}
    assert ur.is_host_sleep_interruption(failure, result, 900.0) is True
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(job, failure, None, result, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True and "_model_unreachable" not in job
    # Without a measured suspend these remain ordinary failures (or model-unreachable).
    assert ur.is_host_sleep_interruption(failure, result, 10.0) is False


def test_host_sleep_detects_saved_generic_model_wait_without_exit_marker():
    generic = RuntimeError("Operation interrupted: waiting for model response (927.1s elapsed).")
    saved_result = {"failed": True, "error": str(generic)}
    job = {"id": "agent-job"}
    assert ur.is_host_sleep_interruption(generic, saved_result, 900.0) is True
    assert ur.is_host_sleep_interruption(generic, {}, 900.0) is True
    assert ur.flag_transient_retry_failure(
        job, generic, None, saved_result, host_slept_s=900.0
    ) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True and "_model_unreachable" not in job
    # Another generic interrupt text is not the model-wait shape.
    assert ur.is_host_sleep_interruption(
        RuntimeError("Operation interrupted: waiting to retry after context compression."), {}, 900.0
    ) is False


def test_host_sleep_detects_wrapped_and_result_only_transport_failures():
    wrapped = RuntimeError("model request failed")
    wrapped.__cause__ = ConnectionResetError("Connection reset by peer")
    assert ur.is_host_sleep_interruption(wrapped, {}, 900.0) is True

    # Exhausted timeout results carry failure_reason=timeout even when the summary wording is generic.
    timeout_result = {"failed": True, "error": "API failed after 3 retries", "failure_reason": "timeout"}
    assert ur.is_host_sleep_interruption(RuntimeError("API failed after 3 retries"), timeout_result, 900.0) is True

    dns_result = {"failed": True, "error": "Hermes can't reach the model provider. You may be offline."}
    assert ur.is_host_sleep_interruption(RuntimeError("model request failed"), dns_result, 900.0) is True

    # DNS/reset text in the result still needs a measured suspend; other failures stay rejected.
    assert ur.is_host_sleep_interruption(RuntimeError("HTTP 500"), {"error": "HTTP 500"}, 900.0) is False
    assert ur.is_host_sleep_interruption(RuntimeError("HTTP 401 unauthorized"), {}, 900.0) is False
    assert ur.is_host_sleep_interruption(
        RuntimeError("Connection reset by peer"), {}, 10.0
    ) is False


def test_flag_host_sleep_flags_agent_job_and_rejects_script_without_capture():
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True
    assert ur.flag_transient_retry_failure(
        {"id": "scripted", "script": "collect.sh"}, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0
    ) is None


def test_host_sleep_retry_is_blocked_when_tools_may_have_run():
    # The model wait came after a tool round: that tool may already have changed state.
    ran = dict(_WAKE_RESULT, tool_calls_attempted=1, tool_calls_refused=0, tools_may_have_run=True)
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, ran, host_slept_s=900.0) is None
    assert "_host_sleep" not in job

    # Same block for a pre-run-script job: no saved script output is set up for a retry.
    scripted = {"id": "scripted", "script": "collect.sh", "_prerun_script_result": (True, "DIFF")}
    assert ur.flag_transient_retry_failure(
        scripted, RuntimeError(_WAKE_ERROR), None, ran, host_slept_s=900.0) is None
    assert "_host_sleep" not in scripted and "_host_sleep_prerun_script" not in scripted

    # An attempted call with no proof it did not run also fails closed.
    unknown = dict(_WAKE_RESULT, tool_calls_attempted=1, tool_calls_refused=0)
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, unknown, host_slept_s=900.0) is None
    assert "_host_sleep" not in job

    # Every attempted call was refused or stopped before its handler: no side effect.
    refused = dict(_WAKE_RESULT, tool_calls_attempted=1, tool_calls_refused=1, tools_may_have_run=False)
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, refused, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True

    # Zero dispatched calls: the export omits the tally keys entirely.
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, _WAKE_RESULT, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True


def test_host_sleep_gate_uses_the_live_agent_tally_before_result_export():
    from types import SimpleNamespace

    from agent import turn_tool_tally

    # The turn raised before exporting a result, but the live tally shows a tool may have run.
    agent = SimpleNamespace()
    turn_tool_tally.reset(agent)
    turn_tool_tally.count_attempt(agent)
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), agent, {}, host_slept_s=900.0) is None
    assert "_host_sleep" not in job

    # A call stopped before its handler is proof no tool ran: retry stays allowed.
    agent = SimpleNamespace()
    turn_tool_tally.reset(agent)
    turn_tool_tally.count_attempt(agent)
    turn_tool_tally.count_not_started(agent._turn_tool_tally)
    job = {"id": "agent-job"}
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), agent, {}, host_slept_s=900.0) == ur.HOST_SLEEP_CAUSE
    assert job["_host_sleep"] is True


def test_host_sleep_after_tool_side_effect_keeps_the_natural_schedule(tmp_cron_home, monkeypatch):
    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    job_id = create_job("daily brief", "every 24h")["id"]
    job = get_job(job_id)
    result = dict(_WAKE_RESULT, tool_calls_attempted=1, tool_calls_refused=0, tools_may_have_run=True)
    assert ur.flag_transient_retry_failure(
        job, RuntimeError(_WAKE_ERROR), None, result, host_slept_s=900.0) is None
    assert finish_completed_run(
        sched._RunDelivery(job=job, success=False, error=_WAKE_ERROR), None, "exec-tool-side-effect")
    stored = get_job(job_id)
    assert stored.get(ur.STATE_KEY) is None
    assert datetime.fromisoformat(stored["next_run_at"]) - datetime.now(UTC) > timedelta(hours=1)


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
