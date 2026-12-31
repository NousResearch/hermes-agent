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
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "17")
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
        expected_run_id=17,
        release_claim=True,
        end_run=True,
        event_payload_extra={"budget_used": 60, "budget_max": 60},
    )


@pytest.mark.parametrize(("review_claimed", "has_run_id"), [(False, True), (True, True), (True, False)])
def test_last_iteration_handoff_survives_worker_finalization(tmp_path, monkeypatch, review_claimed, has_run_id):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="handoff", assignee="worker", max_retries=1, max_iterations=1)
        run_id = kb.claim_task(conn, task_id).current_run_id
        assert kb.request_review(conn, task_id, summary="done", reviewer="r", expected_run_id=run_id)
        if review_claimed:
            assert kb.claim_review_task(conn, task_id)
        handoff = kb.get_task(conn, task_id)
        monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
        if has_run_id:
            monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
        else:
            monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
        _finalize(_LimitAgent(max_iterations=1), final_response="submitted", exit_reason="unknown", api_call_count=1)
        task = kb.get_task(conn, task_id)
        assert task.status == handoff.status
        assert task.current_run_id == handoff.current_run_id
        assert task.consecutive_failures == 0


@pytest.mark.parametrize(("override", "status"), [(None, "blocked"), (2, "ready")])
def test_iteration_timeout_uses_config_unless_task_overrides_it(tmp_path, monkeypatch, override, status):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    (tmp_path / "config.yaml").write_text("kanban:\n  failure_limit: 1\n", encoding="utf-8")
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="bounded", assignee="worker", max_retries=override)
        run_id = kb.claim_task(conn, task_id).current_run_id
        monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

        _finalize(_LimitAgent(max_iterations=1), final_response="incomplete", exit_reason="unknown", api_call_count=1)

        task = kb.get_task(conn, task_id)
        assert task.consecutive_failures == 1
        assert task.status == status
        assert task.current_run_id is None
        assert kb.get_run(conn, run_id).outcome == ("gave_up" if status == "blocked" else "timed_out")
        # An unrelated board edit can recompute readiness before the next tick.
        assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, task_id).status == status


@pytest.mark.parametrize("review", [False, True])
def test_iteration_timeout_uses_dispatcher_limit_across_profiles(tmp_path, monkeypatch, review):
    from pathlib import Path

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.profiles import create_profile

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    worker = create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    (worker / "config.yaml").write_text("kanban:\n  failure_limit: 2\n", encoding="utf-8")
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="bounded", assignee="worker", max_iterations=1)
        if review:
            kb.claim_task(conn, task_id)
            assert kb.request_review(conn, task_id, summary="done", reviewer="worker")
        result = dispatch.dispatch_once(conn, failure_limit=1, spawn_fn=lambda *_a, **_kw: None)
        assert [tid for tid, _, _ in result.spawned] == [task_id]
        run_id = kb.get_task(conn, task_id).current_run_id
        monkeypatch.setenv("HERMES_HOME", str(worker))
        monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
        assert dispatch.resolve_failure_limit(None) == 2

        _finalize(_LimitAgent(max_iterations=1), final_response="incomplete", exit_reason="unknown", api_call_count=1)

        task = kb.get_task(conn, task_id)
        assert (task.status, task.consecutive_failures, task.current_run_id) == ("blocked", 1, None)
        assert kb.get_run(conn, run_id).outcome == "gave_up"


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
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "17")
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
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "17")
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
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "17")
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
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "17")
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
