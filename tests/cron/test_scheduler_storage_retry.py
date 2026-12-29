"""#138160: a cron turn stopped by a locked session store before any tool ran is re-run.

The finalizer stamps ``session_persistence_failed:locked`` when the tool-call row cannot be
saved before its tools run, so the turn ends on an assistant tool call that never executed;
the turn's tool tally (``tool_calls_attempted``) stays absent. A turn that dispatched a tool,
or a job whose pre-run script already ran, must never be re-run automatically. Kept apart
from ``test_scheduler.py`` (over its FILE_LINES cap).
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

import cron.scheduler as sched
from cron import unreachable_retry as ur
from cron.jobs import create_job, get_job
from cron.scheduler_bookkeeping import finish_completed_run
from gateway import session_cron
from hermes_constants import get_hermes_home
from tests.cron.test_scheduler import _run_owned_job

_CALL = {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
_PRE_TOOL = [
    {"role": "user", "content": "run the brief"},
    {"role": "assistant", "content": "", "tool_calls": [_CALL]},
]


_SCOPED_MANUAL = {"manual_run_prompt": "scope this run to invoice 42"}
_EXTRA_FIRE = {"fire_claim": {"at": "2026-01-01T00:00:00+00:00", "by": "m:1", "extra_slot": "2026-01-02T09:00:00+00:00"}}


@pytest.mark.parametrize(("tally", "script", "fields", "flagged"), [
    ({}, None, {}, True),
    ({"tool_calls_attempted": 1, "tool_calls_refused": 0}, None, {}, None),  # a tool was dispatched
    ({}, "consume_trigger.sh", {}, None),  # the pre-run script already ran (and may have used its trigger)
    ({}, "monitor_source.sh", {"monitor": True}, None),  # the monitor stored the changed hash already
    ({}, None, _SCOPED_MANUAL, None),  # completion consumes the one-fire prompt
    ({}, None, _EXTRA_FIRE, None),  # a run-now keeps the pending slot a re-run would move
], ids=["pre-tool", "tool-dispatched", "pre-run-script", "monitor-source", "scoped-manual", "extra-fire"])
def test_run_job_flags_only_a_pre_tool_locked_turn(tmp_path, tally, script, fields, flagged):
    job = {"id": "storage-busy-job", "name": "test", "prompt": "hello", "model": "test-model"}
    if script:
        # The monitor source resolves under the run's profile home (patched below), the pre-run script under HERMES_HOME.
        scripts = (tmp_path if fields.get("monitor") else get_hermes_home()) / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / script).write_text("#!/bin/sh\necho ready\n")
        job["monitor_script" if fields.get("monitor") else "script"] = script
    else:
        job.update(fields)
    fake_db = MagicMock()
    fake_db.get_compression_tip.side_effect = lambda session_id: session_id
    seen = {}
    real_execute = session_cron.execute

    async def capture_bridge_result(authority, ref, row, policy):
        # What crosses back to the firing scheduler, whose bookkeeping reads the flag off it.
        try:
            return await real_execute(authority, ref, row, policy)
        finally:
            seen["flags"] = authority.pending_results[row["admission_id"]]["result"]["cron_job_flags"]

    locked = {
        "failed": True, "completed": False,
        "failure_reason": "session_persistence_failed:locked",
        "error": "session storage was busy", "final_response": "",
        "current_turn_user_idx": 0, "messages": _PRE_TOOL, **tally,
    }
    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("hermes_state_registry.acquire", return_value=fake_db), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value={
             "api_key": "test-key", "base_url": "https://example.invalid/v1",
             "provider": "openrouter", "api_mode": "chat_completions"}), \
         patch("gateway.session_cron.execute", capture_bridge_result), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        mock_agent = MagicMock()
        mock_agent._incremental_persistence_failed = False
        mock_agent.session_api_calls = 1
        mock_agent.run_conversation.return_value = locked
        mock_agent_cls.return_value = mock_agent
        success, _output, _final, error = _run_owned_job(job, tmp_path, fake_db)

    assert success is False
    assert "session storage was busy" in error
    assert seen["flags"].get("_session_storage_busy") is flagged


def test_storage_busy_run_is_rerun_on_a_short_bounded_ladder(tmp_path, monkeypatch):
    """The bookkeeping tail turns the flag into a 1-then-5-minute re-run, then gives the
    job back to its own schedule."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    job_id = create_job("daily research brief", "every 24h")["id"]
    now = datetime.now(UTC)

    for attempt, delay in enumerate((*ur.STORAGE_BUSY_RETRY_DELAYS_SECONDS, None), start=1):
        run = dict(get_job(job_id), _session_storage_busy=True)
        assert finish_completed_run(
            sched._RunDelivery(job=run, success=False, error="session storage was busy"),
            None, f"exec-storage-busy-{attempt}")
        stored = get_job(job_id)
        until_next = datetime.fromisoformat(stored["next_run_at"]) - now
        if delay is None:
            assert stored.get(ur.STATE_KEY) is None
            assert until_next > timedelta(hours=1)
        else:
            assert stored[ur.STATE_KEY]["cause"] == "storage_busy"
            assert timedelta(0) < until_next <= timedelta(seconds=delay + 120)
