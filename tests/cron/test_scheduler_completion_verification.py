"""Fail-closed completion booking for cron runs (#93820).

The scheduler booked every finished run as ``cron_complete`` based on the run
lifecycle alone: a job whose agent turn died after a tool call, mid-API-wait,
or without any assistant text still surfaced as a healthy run (one audited
day held 10 such silently-failed sessions). The fix classifies the session's
LAST message row through the existing ``session_lifecycle_statuses`` helper
before ``end_session``: only a real assistant reply — a plain answer or the
``[SILENT]`` sentinel, both assistant-text rows — books as ``cron_complete``;
anything else books as ``cron_incomplete_no_output``. Classification is
best-effort: a probe failure keeps the historical reason rather than
mislabeling a healthy run.
"""

import os
from types import SimpleNamespace

from gateway import session_cron

import pytest

import cron.scheduler as cron_scheduler
from gateway.session_context import reset_session_vars
from persistence.conversation.sessions import SessionLifecycleStatus
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


class _FakeCronAgent:
    def __init__(self, *args, **kwargs):
        pass

    def run_conversation(self, prompt, *, task_id):
        return {
            "completed": True,
            "failed": False,
            "final_response": "done",
            "turn_exit_reason": "",
        }

    def close(self):
        pass


class _FailingCronAgent(_FakeCronAgent):
    def run_conversation(self, prompt, *, task_id):
        return {
            "completed": False,
            "failed": True,
            "final_response": "⚠️ API error",
            "turn_exit_reason": "api_error",
        }


class _RecordingStore:
    """Storage interface handle double with a configurable lifecycle classification."""

    def __init__(self, *args, **kwargs):
        self.ended: list[tuple[str, str]] = []
        self.lifecycle = type(self).next_lifecycle
        self.sessions = self.lineage = self

    next_lifecycle = "complete"

    def set_title(self, *args, **kwargs):
        return True

    def tip(self, session_id):
        return session_id

    def lifecycle_statuses(self, session_ids):
        if isinstance(type(self).next_lifecycle, Exception):
            raise type(self).next_lifecycle
        return {sid: SessionLifecycleStatus(type(self).next_lifecycle) for sid in session_ids}

    def end(self, session_id, reason):
        self.ended.append((session_id, reason))

    def close(self):
        pass


def _patch_cron_runtime(monkeypatch, tmp_path, *, agent_cls=_FakeCronAgent):
    import run_agent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(run_agent, "AIAgent", agent_cls)
    monkeypatch.setattr(
        "hermes_constants.resolve_reasoning_config", lambda *_a, **_k: None
    )
    # The runtime key is read from the environment (never a literal here);
    # AIAgent and the store are fakes above, so the value is never used.
    monkeypatch.setenv("HERMES_TEST_RUNTIME_KEY", "unused-placeholder")

    def _fake_runtime(**_kwargs):
        return {
            "api_key": os.environ.get("HERMES_TEST_RUNTIME_KEY", ""),
            "base_url": None,
            "provider": "test-provider",
            "api_mode": None,
            "command": None,
            "args": None,
        }

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider", _fake_runtime
    )
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", list)
    monkeypatch.setattr(cron_scheduler, "_get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(cron_scheduler, "get_fallback_chain", lambda _cfg: [])
    monkeypatch.setattr(
        cron_scheduler, "_guard_job_credential_exfil", lambda _job: None
    )


def _run_booked_job(monkeypatch, tmp_path, *, agent_cls=_FakeCronAgent, expect_success=True):
    from persistence_assembly import profile_scope

    db = _RecordingStore()
    owner = SimpleNamespace(persistence=SimpleNamespace(scope=profile_scope(home=tmp_path), serves_same_store=lambda _store: True))
    monkeypatch.setattr("persistence_assembly.open_persistence", lambda _scope, eager=False: db)
    _patch_cron_runtime(monkeypatch, tmp_path, agent_cls=agent_cls)
    token = session_cron._execution.set((owner, "verify-session", "verify-complete", "verify-fire"))
    try:
        result = cron_scheduler.run_job(
            {"id": "verify-complete", "name": "Verification", "prompt": "Do the thing",
             "schedule_display": "manual"}, execution_id="verify-fire")
    finally:
        session_cron._execution.reset(token)
    if expect_success:
        assert result[0] and result[2] == "done", result
    else:
        assert result[0] is False, result
    assert db.ended[0][0] == "verify-session"
    return [db]


@pytest.fixture(autouse=True)
def _clean_state():
    reset_session_vars()
    _RecordingStore.next_lifecycle = "complete"
    yield
    reset_session_vars()


@pytest.mark.parametrize("lifecycle", ("interrupted", "error", "empty"))
def test_run_without_final_assistant_message_books_incomplete(monkeypatch, tmp_path, lifecycle):
    """Non-complete tail shapes ('interrupted', 'error', 'empty') must not
    surface as a healthy complete run."""
    _RecordingStore.next_lifecycle = lifecycle

    instances = _run_booked_job(monkeypatch, tmp_path)

    assert instances, "the store was never opened"
    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_incomplete_no_output"]


def test_run_with_final_assistant_reply_books_complete(monkeypatch, tmp_path):
    """A real assistant reply (plain answer or [SILENT] — both assistant
    text rows) keeps the healthy booking."""
    instances = _run_booked_job(monkeypatch, tmp_path)

    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_complete"]


def test_classification_probe_failure_keeps_historical_reason(monkeypatch, tmp_path):
    """Best-effort metadata: a failing classifier must not mislabel a run."""
    _RecordingStore.next_lifecycle = RuntimeError("db busy")

    instances = _run_booked_job(monkeypatch, tmp_path)

    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_complete"]


def test_failed_run_with_assistant_text_row_books_incomplete(monkeypatch, tmp_path):
    """#164927: a failed run ending in a synthetic assistant-text row (lifecycle
    'complete') must still book cron_incomplete_no_output."""
    _RecordingStore.next_lifecycle = "complete"

    instances = _run_booked_job(
        monkeypatch, tmp_path, agent_cls=_FailingCronAgent, expect_success=False
    )

    assert instances[0].ended == [("verify-session", "cron_incomplete_no_output")]


def test_failed_run_with_failing_lifecycle_probe_books_incomplete(monkeypatch, tmp_path):
    """#164927: run failure outranks lifecycle probe failure; failed runs never
    fall open to cron_complete."""
    _RecordingStore.next_lifecycle = RuntimeError("db busy")

    instances = _run_booked_job(
        monkeypatch, tmp_path, agent_cls=_FailingCronAgent, expect_success=False
    )

    assert instances[0].ended == [("verify-session", "cron_incomplete_no_output")]


def _run_sqlite_booked_job(monkeypatch, tmp_path, sid, *, agent_cls, assistant_text):
    store = storage_handle(tmp_path)
    seed_session(store, sid, "cron")
    seed_messages(
        store, sid,
        {"role": "user", "content": "Do the thing"},
        {"role": "assistant", "content": assistant_text},
    )
    assert store.sessions.lifecycle_statuses([sid])[sid] == SessionLifecycleStatus.COMPLETE

    owner = SimpleNamespace(persistence=store)
    _patch_cron_runtime(monkeypatch, tmp_path, agent_cls=agent_cls)
    token = session_cron._execution.set((owner, sid, "verify-sqlite", "verify-sqlite-fire"))
    try:
        return cron_scheduler.run_job(
            {"id": "verify-sqlite", "name": "Verification", "prompt": "Do the thing",
             "schedule_display": "manual"},
            execution_id="verify-sqlite-fire",
        )
    finally:
        session_cron._execution.reset(token)


def test_real_sqlite_failed_run_with_assistant_text_books_incomplete(monkeypatch, tmp_path):
    """#164927 E2E: real state.db with assistant failure row books cron_incomplete_no_output."""
    sid = "verify-sqlite-failed"
    result = _run_sqlite_booked_job(
        monkeypatch, tmp_path, sid, agent_cls=_FailingCronAgent, assistant_text="⚠️ API error"
    )

    assert result[0] is False, result
    assert storage_handle(tmp_path).sessions.get(sid).end_reason == "cron_incomplete_no_output"


@pytest.mark.parametrize("answer", ("done", "[SILENT]"), ids=("reply", "silent"))
def test_real_sqlite_healthy_run_with_assistant_reply_books_complete(monkeypatch, tmp_path, answer):
    """Positive control: real state.db healthy run with assistant reply or [SILENT] books cron_complete."""
    class _Agent(_FakeCronAgent):
        def run_conversation(self, prompt, *, task_id):
            return {"completed": True, "failed": False, "final_response": answer, "turn_exit_reason": ""}

    sid = "verify-sqlite-complete"
    result = _run_sqlite_booked_job(
        monkeypatch, tmp_path, sid, agent_cls=_Agent, assistant_text=answer
    )

    assert result[0] is True and result[2] == answer, result
    assert storage_handle(tmp_path).sessions.get(sid).end_reason == "cron_complete"


@pytest.mark.parametrize("answer", ("[CRON_FAILURE]\nchild job failed", "   "), ids=("declared", "blank"))
def test_answer_the_job_ledger_fails_books_incomplete(monkeypatch, tmp_path, answer):
    """``run_job`` returns success for these, but the scheduler books the job as failed."""

    class _Agent(_FakeCronAgent):
        def run_conversation(self, prompt, *, task_id):
            return {"final_response": answer, "completed": True, "failed": False}

    sid = "verify-sqlite-ledger-failed"
    _run_sqlite_booked_job(monkeypatch, tmp_path, sid, agent_cls=_Agent, assistant_text="reply text")

    assert storage_handle(tmp_path).sessions.get(sid).end_reason == "cron_incomplete_no_output"
