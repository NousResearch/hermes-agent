"""Regression tests for iteration-limit exit normalization (#61631)."""

from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest

from agent.turn_finalizer import finalize_turn
from gateway.session_results import prepare_result


class _LimitAgent:
    def __init__(
        self,
        *,
        max_iterations=60,
        budget_remaining=0,
        completion_explainer=False,
    ):
        self.max_iterations = max_iterations
        self.iteration_budget = SimpleNamespace(
            remaining=budget_remaining, used=max_iterations, max_total=max_iterations
        )
        self.quiet_mode = True
        self.model = "test-model"
        self.provider = "test-provider"
        self.base_url = ""
        self.session_id = "sess-test"
        self.context_compressor = SimpleNamespace(last_prompt_tokens=0)
        self.session_input_tokens = 0
        self.session_output_tokens = 0
        self.session_cache_read_tokens = 0
        self.session_cache_write_tokens = 0
        self.session_reasoning_tokens = 0
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self.session_total_tokens = 0
        self.session_estimated_cost_usd = 0
        self.session_cost_status = "unknown"
        self.session_cost_source = "test"
        self._tool_guardrail_halt_decision = None
        self._interrupt_message = None
        self._response_was_previewed = False
        self._skill_nudge_interval = 0
        self._iters_since_skill = 0
        self.valid_tool_names = []
        self.persisted_messages = None
        self._handle_max_iterations_called = False
        self._completion_explainer = completion_explainer

    def _handle_max_iterations(self, messages, api_call_count, **_turn):
        self._handle_max_iterations_called = True
        return "summary from extra call"

    def _fire_turn_finishing(self):
        pass

    def _emit_status(self, *_args, **_kwargs):
        pass

    def _safe_print(self, *_args, **_kwargs):
        pass

    def _save_trajectory(self, *_args, **_kwargs):
        pass

    def _cleanup_task_resources(self, *_args, **_kwargs):
        pass

    def _drop_trailing_empty_response_scaffolding(self, messages):
        pass

    def _persist_session(self, messages, conversation_history):
        self.persisted_messages = list(messages)


    def _turn_completion_explainer_enabled(self):
        return self._completion_explainer

    def _format_turn_completion_explanation(self, _reason):
        return "iteration-limit explanation"

    def _drain_pending_steer(self):
        return None

    def clear_interrupt(self):
        pass

    def _sync_external_memory_for_turn(self, **_kwargs):
        pass


def _finalize(
    agent,
    *,
    final_response,
    exit_reason,
    api_call_count=60,
    pending_verification_response=None,
):
    return finalize_turn(
        agent,
        final_response=final_response,
        api_call_count=api_call_count,
        interrupted=False,
        failed=False,
        messages=[{"role": "user", "content": "task"}],
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="task",
        original_user_message="task",
        _should_review_memory=False,
        _turn_exit_reason=exit_reason,
        _pending_verification_response=pending_verification_response,
    )
















@pytest.mark.parametrize(
    ("exit_reason", "interrupted", "failed"),
    [
        ("interrupted_by_user", True, False),
        ("all_retries_exhausted_no_response", False, False),
        ("provider_failure", False, True),
    ],
)
def test_pending_response_does_not_mask_later_terminal_exit(
    monkeypatch, exit_reason, interrupted, failed
):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    agent = _LimitAgent()

    result = finalize_turn(
        agent,
        final_response=None,
        api_call_count=60,
        interrupted=interrupted,
        failed=failed,
        messages=[{"role": "user", "content": "task"}],
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="task",
        original_user_message="task",
        _should_review_memory=False,
        _turn_exit_reason=exit_reason,
        _pending_verification_response="stale premature report",
    )

    assert result["final_response"] is None
    assert result["turn_exit_reason"] == exit_reason
    assert result["completed"] is False
    assert agent._handle_max_iterations_called is False


def test_pending_response_records_kanban_timeout(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-123")
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    agent = _LimitAgent()

    result = _finalize(
        agent,
        final_response=None,
        exit_reason="unknown",
        pending_verification_response="composed report",
    )

    assert result["turn_exit_reason"] == "max_iterations_reached(60/60)"
    record.assert_called_once_with(
        conn,
        "task-123",
        error=ANY,
        outcome="timed_out",
        release_claim=True,
        end_run=True,
        event_payload_extra={"budget_used": 60, "budget_max": 60},
    )


def test_published_pending_candidate_is_not_duplicated_by_finalizer(monkeypatch):
    """When budget exhaustion preserves a verification candidate that is
    already the tail assistant message, the finalizer must NOT append a
    duplicate. The content-comparison guard prevents this. (#65919 §7)
    """
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    agent = _LimitAgent()
    report = "the composed report"

    result = finalize_turn(
        agent,
        final_response=report,
        api_call_count=60,
        interrupted=False,
        failed=False,
        # The candidate is already in messages as the tail assistant.
        messages=[
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": report},
        ],
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="task",
        original_user_message="task",
        _should_review_memory=False,
        _turn_exit_reason="unknown",
        _pending_verification_response=report,
    )

    # The tail assistant already matches final_response — no duplicate appended.
    roles = [m["role"] for m in result["messages"]]
    assert roles == ["user", "assistant"]
    # Persisted messages should also have no duplicate.
    assert agent.persisted_messages is not None
    persisted_roles = [m["role"] for m in agent.persisted_messages]
    assert persisted_roles == ["user", "assistant"]


def test_bounded_fallback_records_kanban_failure_when_interrupted(monkeypatch):
    """When budget is exhausted and the turn was interrupted,
    ``finalize_turn`` must still record a terminal kanban failure via
    the bounded fallback path (#87096).
    """
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-456")
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    agent = _LimitAgent()

    # Budget exhausted (60/60), interrupted, no fallback-eligible exit_reason
    finalize_turn(
        agent,
        final_response=None,
        api_call_count=60,
        interrupted=True,
        failed=False,
        messages=[{"role": "user", "content": "task"}],
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="task",
        original_user_message="task",
        _should_review_memory=False,
        _turn_exit_reason="interrupted_by_user",
    )

    # The bounded fallback must fire even though interrupted=True
    # makes budget_fallback_eligible=False.
    record.assert_called_once()
    args, kwargs = record.call_args
    assert args[1] == "task-456"
    assert kwargs["outcome"] == "timed_out"
    assert kwargs["release_claim"] is True
    assert kwargs["end_run"] is True
    assert kwargs["event_payload_extra"]["budget_used"] == 60
    assert kwargs["event_payload_extra"]["budget_max"] == 60


def test_bounded_fallback_records_kanban_failure_when_failed(monkeypatch):
    """When budget is exhausted and the turn failed,
    the bounded fallback must still record a terminal kanban failure (#87096).
    """
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-789")
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    agent = _LimitAgent()

    finalize_turn(
        agent,
        final_response=None,
        api_call_count=60,
        interrupted=False,
        failed=True,
        messages=[{"role": "user", "content": "task"}],
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="task",
        original_user_message="task",
        _should_review_memory=False,
        _turn_exit_reason="provider_failure",
    )

    record.assert_called_once()
    args, kwargs = record.call_args
    assert args[1] == "task-789"
    assert kwargs["outcome"] == "timed_out"


def test_bounded_fallback_does_not_fire_without_kanban_task(monkeypatch):
    """When budget is exhausted and interrupted but no kanban task is
    active, the bounded fallback must NOT fire (#87096).
    """
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    agent = _LimitAgent()

    finalize_turn(
        agent,
        final_response=None,
        api_call_count=60,
        interrupted=True,
        failed=False,
        messages=[{"role": "user", "content": "task"}],
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="task",
        original_user_message="task",
        _should_review_memory=False,
        _turn_exit_reason="interrupted_by_user",
    )

    record.assert_not_called()


def test_bounded_fallback_does_not_fire_when_budget_not_exhausted(monkeypatch):
    """When budget is NOT exhausted but turn is interrupted and a kanban
    task is active, the bounded fallback must NOT fire (#87096).
    """
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-999")
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    agent = _LimitAgent(budget_remaining=60)

    # api_call_count=10, max_iterations=60 — budget NOT exhausted
    finalize_turn(
        agent,
        final_response=None,
        api_call_count=10,
        interrupted=True,
        failed=False,
        messages=[{"role": "user", "content": "task"}],
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="task",
        original_user_message="task",
        _should_review_memory=False,
        _turn_exit_reason="interrupted_by_user",
    )

    record.assert_not_called()


@pytest.mark.parametrize("scope", ["child", "non-owner"])
def test_budget_exhausted_child_does_not_record_parent_kanban_timeout(monkeypatch, scope):
    """An in-process delegate_task child (or cron run) inherits ``HERMES_KANBAN_TASK`` from
    the dispatcher worker; exhausting ITS budget must not record ``timed_out`` against the
    parent's task or release the parent's claim (#112817)."""
    from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_parent")
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    agent = _LimitAgent()

    ctx = delegated_child_context if scope == "child" else non_dispatcher_owned_context
    with ctx():
        finalize_turn(
            agent,
            final_response=None,
            api_call_count=60,
            interrupted=True,
            failed=False,
            messages=[{"role": "user", "content": "task"}],
            conversation_history=[],
            effective_task_id="task",
            turn_id="turn",
            user_message="task",
            original_user_message="task",
            _should_review_memory=False,
            _turn_exit_reason="interrupted_by_user",
        )

    record.assert_not_called()


def test_finalize_turn_starts_the_title_upgrade_the_prologue_held_back():
    """#117296: the turn prologue leaves a same-endpoint title upgrade unstarted on the agent; the finalizer
    is the only place that may start it, and only once the model request is done."""
    import threading

    ran = threading.Event()
    agent = _LimitAgent()
    agent._deferred_title_upgrade = threading.Thread(target=ran.set, daemon=True)
    _finalize(agent, final_response="done", exit_reason="text_response(1)", api_call_count=1)
    assert ran.wait(timeout=5), "deferred title upgrade never started"
    assert agent._deferred_title_upgrade is None

class _ExplainingAgent(_LimitAgent):
    def _format_turn_completion_explanation(self, _reason, *_args, **_kwargs):
        return "Hermes stopped this turn."


@pytest.mark.parametrize(("exit_reason", "final_response"), [
    ("redirect_restart_limit_exceeded", ""),
    ("rebuilt_restart_limit_exceeded", None),
    ("empty_response_exhausted", "(empty)"),
    ("local_processing_error(KeyError: 'x')", "Hermes hit an internal error while processing the reply."),
    ("guardrail_halt", "Hermes stopped the tool loop: read_file kept failing."),
])
def test_hermes_stop_notice_at_the_cap_is_not_a_kept_answer(monkeypatch, exit_reason, final_response):
    """#179342: a Hermes-authored stop notice must never settle as ``partial`` model text."""
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    agent = _ExplainingAgent(completion_explainer=True)

    result = _finalize(agent, final_response=final_response, exit_reason=exit_reason)

    assert result["final_response"]
    assert result["completed"] is False
    assert result["answer_kept"] is False
    _outcome, stored = prepare_result({"payload": {}}, result["final_response"], "completed", {"result": result})
    assert _outcome == "failed"
    assert not stored["result"].get("partial")


def test_model_text_at_the_cap_still_reads_as_kept(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    agent = _ExplainingAgent(completion_explainer=True)

    result = _finalize(agent, final_response="Here is what I found so far.", exit_reason="rebuilt_restart_limit_exceeded")

    assert "answer_kept" not in result
    _outcome, stored = prepare_result({"payload": {}}, result["final_response"], "completed", {"result": result})
    assert stored["result"].get("partial") is True


# ---------------------------------------------------------------------------
# #177332: run/claim ownership guard on _record_kanban_budget_exhausted
# ---------------------------------------------------------------------------


def test_budget_exhausted_stale_worker_does_not_clobber_successor_run(tmp_path, monkeypatch):
    """A stale worker whose run was reclaimed and replaced by a newer run must not
    close the successor's run, release its claim (ghost worker), increment its
    failure count, or spuriously trip the circuit breaker (#177332)."""
    import logging
    from agent.turn_finalizer import _record_kanban_budget_exhausted
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))

    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="Ownership race", assignee="builder", max_retries=2)
        run1 = kb.claim_task(conn, tid, claimer="worker:1")
        assert run1 is not None and run1.current_run_id is not None and run1.claim_lock
        r1_id, r1_lock = run1.current_run_id, run1.claim_lock

        assert kb.reclaim_task(conn, tid, reason="stale")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET consecutive_failures = 1 WHERE id = ?", (tid,))
        run2 = kb.claim_task(conn, tid, claimer="worker:2")
        assert run2 is not None and run2.current_run_id is not None and run2.claim_lock
        r2_id, r2_lock = run2.current_run_id, run2.claim_lock
        assert r2_id != r1_id
        events_before = len(kb.list_events(conn, tid))

        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(r1_id))
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", r1_lock)

        _record_kanban_budget_exhausted(tid, 60, 60, logging.getLogger("test"))

        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == "running"
        assert task.current_run_id == r2_id
        assert task.claim_lock == r2_lock
        assert task.consecutive_failures == 1

        r2_row = conn.execute(
            "SELECT status, outcome, ended_at FROM task_runs WHERE id = ?", (r2_id,),
        ).fetchone()
        assert r2_row["status"] == "running"
        assert r2_row["outcome"] is None
        assert r2_row["ended_at"] is None
        assert len(kb.list_events(conn, tid)) == events_before


@pytest.mark.parametrize("final_status", ["done", "review", "ready"])
@pytest.mark.parametrize("pin_env", [True, False])
def test_budget_exhausted_stale_worker_does_not_block_already_settled_task(
    tmp_path, monkeypatch, final_status, pin_env,
):
    """Once a task has left ``running`` (completed, sent to review, or reclaimed to
    ready), a late budget-exhausted fallback must be a complete no-op even when
    ``consecutive_failures`` is one step below ``max_retries`` (#177332)."""
    import logging
    from agent.turn_finalizer import _record_kanban_budget_exhausted
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))

    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="Already settled", assignee="builder", max_retries=2)
        run1 = kb.claim_task(conn, tid, claimer="worker:1")
        assert run1 is not None and run1.current_run_id is not None and run1.claim_lock

        if final_status == "done":
            assert kb.complete_task(conn, tid, summary="finished", expected_run_id=run1.current_run_id)
        elif final_status == "review":
            assert kb.request_review(conn, tid, summary="ready for review", expected_run_id=run1.current_run_id)
        else:
            assert kb.reclaim_task(conn, tid, reason="reclaimed")

        # Put the failure counter right on the breaker edge (1/2) to catch spurious trips.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET consecutive_failures = 1 WHERE id = ?", (tid,))
        events_before = len(kb.list_events(conn, tid))

        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        if pin_env:
            monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run1.current_run_id))
            monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", run1.claim_lock)
        else:
            monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
            monkeypatch.delenv("HERMES_KANBAN_CLAIM_LOCK", raising=False)

        _record_kanban_budget_exhausted(tid, 60, 60, logging.getLogger("test"))

        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == final_status
        assert task.consecutive_failures == 1
        assert len(kb.list_events(conn, tid)) == events_before


def test_budget_exhausted_live_owner_records_once_and_is_idempotent(tmp_path, monkeypatch):
    """A live worker that still owns its run records ``timed_out`` once, closes its
    run, and releases its claim; a repeat call is a pure no-op."""
    import logging
    from agent.turn_finalizer import _record_kanban_budget_exhausted
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))

    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="Live owner", assignee="builder", max_retries=3)
        run1 = kb.claim_task(conn, tid, claimer="worker:1")
        assert run1 is not None and run1.current_run_id is not None and run1.claim_lock

        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run1.current_run_id))
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", run1.claim_lock)

        _record_kanban_budget_exhausted(tid, 60, 60, logging.getLogger("test"))

        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == "ready"
        assert task.current_run_id is None
        assert task.claim_lock is None
        assert task.consecutive_failures == 1
        run_row = conn.execute(
            "SELECT status, outcome, ended_at FROM task_runs WHERE id = ?", (run1.current_run_id,),
        ).fetchone()
        assert run_row["status"] == "timed_out"
        assert run_row["outcome"] == "timed_out"
        assert run_row["ended_at"] is not None
        events_after_first = len(kb.list_events(conn, tid))

        # Second call for the same closed run must not double-count or append another event.
        _record_kanban_budget_exhausted(tid, 60, 60, logging.getLogger("test"))

        task2 = kb.get_task(conn, tid)
        assert task2 is not None
        assert task2.status == "ready"
        assert task2.consecutive_failures == 1
        assert len(kb.list_events(conn, tid)) == events_after_first


def test_budget_exhausted_rejects_mismatched_claim_lock_and_invalid_run_id(tmp_path, monkeypatch):
    """Mismatched claim_lock or malformed HERMES_KANBAN_RUN_ID fails closed without
    mutating the live run (#177332)."""
    import logging
    from agent.turn_finalizer import _record_kanban_budget_exhausted
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))

    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="Guard check", assignee="builder", max_retries=2)
        run1 = kb.claim_task(conn, tid, claimer="worker:1")
        assert run1 is not None and run1.current_run_id is not None and run1.claim_lock
        events_before = len(kb.list_events(conn, tid))

        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        # 1. Right run_id, wrong claim_lock -> must not mutate.
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run1.current_run_id))
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "wrong-lock")
        _record_kanban_budget_exhausted(tid, 60, 60, logging.getLogger("test"))

        # 2. Malformed run_id -> must fail closed before touching the DB.
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "not-an-int")
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", run1.claim_lock)
        _record_kanban_budget_exhausted(tid, 60, 60, logging.getLogger("test"))

        task = kb.get_task(conn, tid)
        assert task is not None
        assert task.status == "running"
        assert task.current_run_id == run1.current_run_id
        assert task.claim_lock == run1.claim_lock
        assert task.consecutive_failures == 0
        assert len(kb.list_events(conn, tid)) == events_before


def test_finalize_turn_forwards_run_id_and_claim_lock_on_budget_exhausted(monkeypatch):
    """finalize_turn forwards the pinned HERMES_KANBAN_RUN_ID and HERMES_KANBAN_CLAIM_LOCK
    to _record_task_failure so the DB write is ownership-checked."""
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-own")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "42")
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "lock-42")
    record = MagicMock(name="record_task_failure")
    conn = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("hermes_cli.kanban_db_connect.connect", lambda: conn)
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._record_task_failure", record)
    agent = _LimitAgent()

    _finalize(agent, final_response=None, exit_reason="unknown", pending_verification_response="report")

    record.assert_called_once_with(
        conn,
        "task-own",
        error=ANY,
        outcome="timed_out",
        release_claim=True,
        end_run=True,
        event_payload_extra={"budget_used": 60, "budget_max": 60},
        expected_run_id=42,
        expected_claim_lock="lock-42",
    )
