"""#178242: a cron turn deferred by a concurrent compression before any model call is re-run.

The turn loop ends such a turn with the soft ``compression_deferred`` result (``failed`` stays
False, ``completed`` is False) on the contract that the caller's next message retries — a contract
cron cannot honor, so the scheduler booked the run failed and the occurrence was lost. The
scheduler now flags the failure like a locked-store turn (#138160): recurring jobs re-run on the
short bounded ladder, the interim notice is held. A deferral after a model call may have run tools
earlier in the turn and is never re-run automatically. Kept apart from ``test_scheduler.py``
(over its FILE_LINES cap).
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

_DEFERRED_TEXT = (
    "Context compression is already running for this session. Please retry in a moment — "
    "your next message will be processed once the concurrent compression finishes."
)
_MESSAGES = [
    {"role": "user", "content": "run the brief"},
    {"role": "assistant", "content": "earlier reply", "tool_calls": [
        {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
    {"role": "tool", "content": "ok", "tool_call_id": "call-1"},
]


def _deferred(api_calls: int) -> dict:
    """The exact shape ``agent.conversation_loop._compression_deferred_result`` returns."""
    return {
        "final_response": _DEFERRED_TEXT, "messages": _MESSAGES, "completed": False,
        "api_calls": api_calls, "error": _DEFERRED_TEXT, "partial": True,
        "failed": False, "compression_deferred": True, "compression_deferred_reason": "lock",
        "current_turn_user_idx": 0,
    }


@pytest.mark.parametrize(("api_calls", "script", "flagged"), [
    (0, None, True),
    (1, None, None),  # a model call completed: a tool may have run earlier in the turn
    (0, "consume_trigger.sh", None),  # the pre-run script already ran (and may have used its trigger)
], ids=["zero-call", "after-a-model-call", "pre-run-script"])
def test_run_job_flags_only_a_zero_call_deferred_turn(tmp_path, api_calls, script, flagged):
    job = {"id": "deferred-job", "name": "test", "prompt": "hello", "model": "test-model"}
    if script:
        scripts = get_hermes_home() / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        (scripts / script).write_text("#!/bin/sh\necho ready\n")
        job["script"] = script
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
        mock_agent.session_api_calls = api_calls
        mock_agent.run_conversation.return_value = _deferred(api_calls)
        mock_agent_cls.return_value = mock_agent
        success, _output, _final, error = _run_owned_job(job, tmp_path, fake_db)

    assert success is False
    assert error.endswith(_DEFERRED_TEXT)  # the turn's own text, never a delivered reply
    assert seen["flags"].get("_compression_deferred") is flagged
    assert seen["flags"].get("_session_storage_busy") is None


def test_deferred_turn_raises_through_the_scheduler_so_the_ladder_sees_it():
    """``_final_response_from_result`` keeps raising (the run is a failure, not a silent
    success carrying the deferral text as its reply) — the classifier reads the result shape."""
    with pytest.raises(RuntimeError) as raised:
        sched._final_response_from_result(_deferred(0), "jid", "job", object())
    assert str(raised.value) == _DEFERRED_TEXT
    assert ur.flag_transient_retry_failure({}, raised.value, None, _deferred(0)) == "compression_deferred"
    assert ur.flag_transient_retry_failure({}, raised.value, None, _deferred(2)) is None
    assert ur.COMPRESSION_DEFERRED_RETRY_DELAYS_SECONDS == (60, 300)  # one summary call, not an outage


def test_deferred_run_is_rerun_on_a_short_bounded_ladder(tmp_path, monkeypatch):
    """The bookkeeping tail turns the flag into a 1-then-5-minute re-run, then gives the
    job back to its own schedule."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    job_id = create_job("daily research brief", "every 24h")["id"]
    now = datetime.now(UTC)

    for attempt, delay in enumerate((*ur.COMPRESSION_DEFERRED_RETRY_DELAYS_SECONDS, None), start=1):
        run = dict(get_job(job_id), _compression_deferred=True)
        # The interim failure notice waits while a re-run is planned (scheduler delivery hold).
        assert ur.will_retry(run) is (delay is not None)
        assert finish_completed_run(
            sched._RunDelivery(job=run, success=False, error=_DEFERRED_TEXT),
            None, f"exec-compression-deferred-{attempt}")
        stored = get_job(job_id)
        until_next = datetime.fromisoformat(stored["next_run_at"]) - now
        if delay is None:
            assert stored.get(ur.STATE_KEY) is None
            assert until_next > timedelta(hours=1)
        else:
            assert stored[ur.STATE_KEY]["cause"] == "compression_deferred"
            assert timedelta(0) < until_next <= timedelta(seconds=delay + 120)
