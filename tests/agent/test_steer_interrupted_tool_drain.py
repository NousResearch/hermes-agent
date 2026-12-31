"""A queued correction counts as sent only once a model request carrying it is dispatched.

A gateway transfer steered into a running turn (a ticketed steer) is drained into the transcript by the
post-tool-batch drain. When the turn is interrupted while that tool runs (the liveness watchdog, which
has just told the user the correction is "not yet read; kept queued and will run once"), the loop exits
before the next model call. The drained correction used to read ``needs_confirmation`` and its owner's
withdrawal failed, so it never ran. Undispatched, it must stay unread for its owner (and out of the
transcript, so the re-run is not a duplicate); once dispatched it is never handed back.
"""

from __future__ import annotations

from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import turn_liveness
from hermes_state import SessionDB
from tests.agent.test_run_agent import _mock_response
from tools.registry import registry

_PROBE = "steer_drain_probe"
_DURING_TOOL: list = []
SESSION = "steer-interrupted-tool-drain"
TRANSFER = "TRANSFERRED_CORRECTION_TEXT"


def _probe(args, **_kw):
    for fn in _DURING_TOOL:
        fn()
    return "probe ok"


registry.register(
    name=_PROBE, toolset="utility",
    schema={"name": _PROBE, "description": "probe", "parameters": {"type": "object", "properties": {}}},
    handler=_probe, override=True)


@pytest.fixture(autouse=True)
def _clear_tool_hooks():
    _DURING_TOOL.clear()
    yield
    _DURING_TOOL.clear()


def _agent(db: SessionDB):
    from run_agent import AIAgent
    schema = {"type": "function", "function": {
        "name": _PROBE, "description": "probe", "parameters": {"type": "object", "properties": {}}}}
    with (patch("tools.schemas.get_tool_definitions", return_value=[schema]),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI")):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True,
                        session_db=db, session_id=SESSION)
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _watchdog_abort(agent, promises: list):
    """What the liveness watchdog does: reconcile (and tell the user), then interrupt the turn."""
    promises.append(turn_liveness.reconcile_steer_tickets(agent))
    agent.interrupt("turn stalled", hard_cancel=True, tool_reason="turn liveness watchdog")


def _drop_steer_flush(agent):
    """Simulate a failed incremental write for the drained steer row while letting pre-tool dispatch
    recording succeed, so only the dispatch boundary (not the persisted-row guard) protects it."""
    real_flush = agent._flush_messages_to_session_db

    def _flush(messages, *args, **kwargs):
        if any(TRANSFER in (m.get("content") or "") for m in messages if isinstance(m, dict)):
            return None
        return real_flush(messages, *args, **kwargs)

    return patch.object(agent, "_flush_messages_to_session_db", side_effect=_flush)


def _run(tmp_path, *, interrupt_during_second_call: bool):
    db = SessionDB(tmp_path / "state.db")
    agent, calls, promises = _agent(db), [], []

    def model_call(api_kwargs):
        calls.append([m.get("content") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        if interrupt_during_second_call:
            _watchdog_abort(agent, promises)
            raise InterruptedError("watchdog cancelled the in-flight request")
        return _mock_response(content="done", finish_reason="stop")

    _DURING_TOOL.append(lambda: agent.steer(TRANSFER, ticket="adm-1"))
    if not interrupt_during_second_call:
        _DURING_TOOL.append(lambda: _watchdog_abort(agent, promises))
    agent._interruptible_api_call = model_call
    try:
        if interrupt_during_second_call:
            with _drop_steer_flush(agent), patch.object(agent, "_persist_session"):
                result = agent.run_conversation("do the task")
        else:
            result = agent.run_conversation("do the task")
        transcript = [m.get("content") or "" for m in db.get_messages(SESSION)]
    finally:
        db.close()
    return agent, result, calls, promises, transcript


def test_correction_drained_after_the_interrupt_but_never_dispatched_stays_unread(tmp_path):
    agent, result, calls, promises, transcript = _run(tmp_path, interrupt_during_second_call=False)
    assert result["interrupted"] is True and len(calls) == 1, "no model call after the interrupt"
    assert promises == [{"adm-1": "pending"}], "the watchdog promised it runs once"
    # The promise holds: still unread, so the owner's settlement returns it to its queue place...
    assert turn_liveness.reconcile_steer_tickets(agent) == {"adm-1": "pending"}
    assert agent.steer_evidence("adm-1") is None
    assert agent.withdraw_steer("adm-1") is True
    # ...and the transcript never took it, so that one run is not a duplicate.
    assert not any(TRANSFER in text for text in transcript), transcript


@pytest.mark.parametrize("fits_after_wait", [True, False])
def test_over_window_lock_defer_preserves_undispatched_correction(tmp_path, fits_after_wait):
    """Keep corrections for a retry and hand them back only if the turn ends unsent."""
    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    agent.compression_enabled = True
    agent.context_compressor.context_length = 262_144
    agent.context_compressor.threshold_tokens = 196_608
    _DURING_TOOL.append(lambda: agent.steer("use yaml"))
    _DURING_TOOL.append(lambda: agent.steer(TRANSFER, ticket="unsent"))
    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))
    agent._interruptible_api_call = MagicMock(side_effect=[
        _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call]),
        _mock_response(content="done", finish_reason="stop"),
    ])

    def busy(messages, system_message, **kwargs):
        assert kwargs["trigger"] == "pre_api"
        agent._compression_skipped_due_to_lock = True
        return messages, system_message

    agent._compress_context = MagicMock(side_effect=busy)

    def estimate(messages, anchor):
        if fits_after_wait and agent._compress_context.called:
            return 100
        return 264_936 if any(row["role"] == "tool" for row in messages) else 100

    try:
        with patch("agent.turn_request_assembly.anchored_context_tokens", side_effect=estimate):
            result = agent.run_conversation("do the task")
        if fits_after_wait:
            agent._compress_context.assert_called_once()
            assert agent._interruptible_api_call.call_count == result["api_calls"] == agent.iteration_budget.used == 2
            sent = agent._interruptible_api_call.call_args.args[0]["messages"]
            for correction in ("use yaml", TRANSFER):
                assert sum(correction in (row.get("content") or "") for row in sent) == 1
            assert not result.get("pending_steer")
            assert not agent.withdraw_steer("unsent")
            return
        agent._interruptible_api_call.assert_called_once()
        assert result["compression_deferred"] is True
        assert result["api_calls"] == agent.iteration_budget.used == 1
        for rows in (result["messages"], db.get_messages(SESSION)):
            assert any(row["role"] == "tool" for row in rows)
            assert not any(TRANSFER in (row.get("content") or "") for row in rows)
            assert not any("use yaml" in (row.get("content") or "") for row in rows)
        assert result["pending_steer"] == "use yaml"
        assert agent.withdraw_steer("unsent") is True
        assert agent.withdraw_steer("unsent") is False
        assert agent._drain_pending_steer() is None
    finally:
        db.close()


def test_correction_dispatched_before_the_interrupt_is_never_handed_back(tmp_path):
    agent, result, calls, promises, _transcript = _run(tmp_path, interrupt_during_second_call=True)
    assert result["interrupted"] is True and len(calls) == 2
    assert any(TRANSFER in (text or "") for text in calls[1] if isinstance(text, str)), "the request carried it"
    assert promises == [{"adm-1": "needs_confirmation"}]
    assert agent.steer_evidence("adm-1") == "needs_confirmation"
    assert agent.withdraw_steer("adm-1") is False, "dispatched: re-running it would duplicate it"


@pytest.mark.parametrize("truncated, steer_during, expected", [
    ("The correction says to use the other file, so I", "tool", "consumed"),  # a real partial reply read it
    (None, "tool", "needs_confirmation"),  # an empty truncation is no evidence the model read it
    ("Unrelated partial answer, so I", "truncated_call", "pending"),  # that request never carried it
])
def test_truncated_reply_counts_only_when_it_answered_the_dispatched_correction(
        tmp_path, truncated, steer_during, expected):
    """finish_reason=length takes the truncation path, which skips the response intake; a continuation that
    then stalls must still report a correction the truncated reply answered as consumed, never unanswered."""
    db = SessionDB(tmp_path / "state.db")
    agent, calls, promises = _agent(db), [], []

    def model_call(api_kwargs):
        calls.append(api_kwargs)
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        if len(calls) == 2:
            if steer_during == "truncated_call":
                agent.steer(TRANSFER, ticket="adm-1")
            return _mock_response(content=truncated, finish_reason="length")
        _watchdog_abort(agent, promises)  # the continuation stalls
        raise InterruptedError("watchdog cancelled the in-flight continuation")

    if steer_during == "tool":
        _DURING_TOOL.append(lambda: agent.steer(TRANSFER, ticket="adm-1"))
    agent._interruptible_api_call = model_call
    try:
        result = agent.run_conversation("do the task")
    finally:
        db.close()
    assert result["interrupted"] is True and len(calls) == 3, len(calls)
    assert promises == [{"adm-1": expected}]
    assert agent.steer_evidence("adm-1") == (None if expected == "pending" else expected)


def test_interrupted_iteration_summary_never_hands_back_dispatched_correction(tmp_path):
    """Greptile P1: when iteration budget runs out after a post-tool steer drain, the summary request
    carries ``messages`` directly through ``_interruptible_api_call``; interrupting that summary
    after dispatch must NOT hand the already-sent correction back for a duplicate run."""
    db = SessionDB(tmp_path / "state.db")
    agent, calls, promises = _agent(db), [], []
    agent.max_iterations = 1

    def model_call(api_kwargs):
        calls.append([m.get("content") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        _watchdog_abort(agent, promises)
        raise InterruptedError("interrupted during summary request")

    _DURING_TOOL.append(lambda: agent.steer(TRANSFER, ticket="adm-sum"))
    agent._interruptible_api_call = model_call
    try:
        with _drop_steer_flush(agent), patch.object(agent, "_persist_session"):
            result = agent.run_conversation("do the task")
    finally:
        db.close()
    assert result["interrupted"] is True and len(calls) == 2
    assert any(TRANSFER in (text or "") for text in calls[1] if isinstance(text, str))
    assert agent.steer_evidence("adm-sum") == "needs_confirmation"
    assert agent.withdraw_steer("adm-sum") is False


def test_abort_turn_on_interrupt_restores_undispatched_staged_steer_before_persisting(tmp_path):
    """Sibling exit ``abort_turn_on_interrupt`` must take back undispatched staged steers before
    ``_persist_session`` so the row is neither persisted nor lost."""
    from agent.turn_interrupt_exit import abort_turn_on_interrupt
    from agent.voice_turn_route import spoken_steer_row

    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    persisted: list = []
    agent._persist_session = lambda msgs, _hist: persisted.extend(list(msgs))
    try:
        agent.steer(TRANSFER, ticket="adm-abort")
        drained = agent._drain_pending_steer()
        assert drained == TRANSFER
        messages = [{"role": "user", "content": "do the task"}, spoken_steer_row(agent, drained)]
        result = abort_turn_on_interrupt(
            agent, messages, [], 1, abort_message="aborted", interrupt_text="interrupted",
        )
    finally:
        db.close()
    assert result["interrupted"] is True
    assert not any(TRANSFER in (m.get("content") or "") for m in persisted)
    assert agent.steer_evidence("adm-abort") is None
    assert agent.withdraw_steer("adm-abort") is True


def test_non_interrupt_exit_and_redirect_drain_restore_undispatched_corrections(tmp_path):
    """Non-interrupt turn exits (budget/preflight/normal) and undispatched redirect drains must
    also take back staged corrections so none stay falsely marked sent."""
    from agent.conversation_loop import _apply_active_turn_redirect
    from agent.interrupt_control import take_back_undispatched_steers
    from agent.turn_finalizer import _restore_unsubmitted_corrections
    from agent.voice_turn_route import spoken_steer_row

    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    try:
        # Non-interrupt finalizer exit restores staged steer row.
        agent.steer(TRANSFER, ticket="adm-nonint")
        drained = agent._drain_pending_steer()
        messages = [{"role": "user", "content": "start"}, spoken_steer_row(agent, drained)]
        _restore_unsubmitted_corrections(agent, messages, interrupted=False)
        assert not any(TRANSFER in (m.get("content") or "") for m in messages)
        assert agent.steer_evidence("adm-nonint") is None
        assert agent.withdraw_steer("adm-nonint") is True

        # Redirect drained into messages but interrupted before next model dispatch is also taken back.
        agent._model_request_active.set()
        assert agent.redirect("use yaml", ticket="adm-redir-stage") is True
        redir_text = agent._drain_pending_redirect()
        assert redir_text == "use yaml"
        redir_messages = [{"role": "user", "content": "start"}]
        _apply_active_turn_redirect(agent, redir_messages, redir_text)
        assert take_back_undispatched_steers(agent, redir_messages) == 1
        assert not any("use yaml" in (m.get("content") or "") for m in redir_messages)
        assert agent.steer_evidence("adm-redir-stage") is None
        assert agent.withdraw_steer("adm-redir-stage") is True
    finally:
        db.close()


def test_compaction_detaches_staged_steer_and_copied_rows_still_take_back(tmp_path):
    """Post-tool compaction must not persist an undispatched staged steer, and even a dict copy of
    a staged row still matches by stage ID when taken back before dispatch."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.interrupt_control import (
        detach_undispatched_steer_rows,
        reattach_undispatched_steer_rows,
        take_back_undispatched_steers,
    )
    from agent.voice_turn_route import spoken_steer_row

    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    try:
        agent.steer(TRANSFER, ticket="adm-compact")
        drained = agent._drain_pending_steer()
        row = spoken_steer_row(agent, drained)
        messages = [{"role": "user", "content": "start"}, row]

        # Simulate rotating compaction: detach staged rows, mark remaining persisted, replace list, reattach.
        detached = detach_undispatched_steer_rows(agent, messages)
        assert len(detached) == 1 and len(messages) == 1
        messages[0][_DB_PERSISTED_MARKER] = True
        compacted = [{"role": "user", "content": "summary", _DB_PERSISTED_MARKER: True}]
        reattach_undispatched_steer_rows(compacted, [m.copy() for m in detached])

        # Interrupt before next model request: copied row still matches by stage ID and restores cleanly.
        assert take_back_undispatched_steers(agent, compacted) == 1
        assert not any(TRANSFER in (m.get("content") or "") for m in compacted)
        assert agent.steer_evidence("adm-compact") is None
        assert agent.withdraw_steer("adm-compact") is True
    finally:
        db.close()


def test_begin_iteration_redirect_keeps_staged_row_unpersisted_until_dispatch(tmp_path):
    """begin_iteration persists the interrupted assistant checkpoint without prematurely persisting
    the staged redirect user row, so a pre-dispatch interrupt can still take it back cleanly."""
    from agent.interrupt_control import take_back_undispatched_steers
    from agent.turn_iteration_prep import begin_iteration

    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    try:
        agent._model_request_active.set()
        assert agent.redirect("use yaml instead", ticket="adm-begin-redir") is True
        messages = [{"role": "user", "content": "start"}]
        # Interrupt arrives right after redirect is applied in begin_iteration, before dispatch.
        start = begin_iteration(
            agent,
            messages=messages,
            conversation_history=[],
            original_user_message="start",
            api_call_count=0,
            interrupted=False,
            _turn_exit_reason=None,
        )
        assert start.action == "break" and start.interrupted is True
        # SQLite must not have persisted the undispatched redirect row.
        persisted_rows = db.get_messages(agent.session_id)
        assert not any("use yaml instead" in (r.get("content") or "") for r in persisted_rows)
        # Pre-dispatch interrupt takes the staged redirect back cleanly.
        assert take_back_undispatched_steers(agent, messages) == 1
        assert not any("use yaml instead" in (m.get("content") or "") for m in messages)
        assert agent.steer_evidence("adm-begin-redir") is None
        assert agent.withdraw_steer("adm-begin-redir") is True
    finally:
        db.close()


def test_begin_iteration_redirect_on_tool_tail_and_simultaneous_steer_preserve_staging_and_order(tmp_path):
    """A redirect landing on a tool-result tail must keep its own drain slot (not clobbered by the
    tool-tail steer drain), and a simultaneous pending steer + redirect must preserve [tool, steer,
    assistant, redirect] order without persisting either undispatched correction."""
    from agent.interrupt_control import take_back_undispatched_steers
    from agent.turn_iteration_prep import begin_iteration

    for with_steer in (False, True):
        case_dir = tmp_path / f"case-{with_steer}"
        case_dir.mkdir()
        db = SessionDB(case_dir / "state.db")
        agent = _agent(db)
        try:
            messages = [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "tc1", "type": "function", "function": {"name": "probe", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "tc1", "content": "ok"},
            ]
            if with_steer:
                agent.steer("first steer", ticket="adm-s")
            agent._model_request_active.set()
            assert agent.redirect("then redirect", ticket="adm-r") is True
            agent._current_streamed_assistant_text = "draft"

            start = begin_iteration(
                agent,
                messages=messages,
                conversation_history=[],
                original_user_message="start",
                api_call_count=0,
                interrupted=False,
                _turn_exit_reason=None,
            )
            assert start.action == "break" and start.interrupted is True
            persisted = [r.get("content") or "" for r in db.get_messages(agent.session_id)]
            assert not any("then redirect" in c for c in persisted)
            if with_steer:
                assert not any("first steer" in c for c in persisted)
                # Order preserved: tool -> first steer -> assistant draft -> then redirect.
                tail_roles = [m.get("role") for m in messages[2:]]
                assert tail_roles == ["tool", "user", "assistant", "user"]
                assert "first steer" in messages[3]["content"]
                assert messages[5]["content"] == "then redirect"

            expected_taken = 2 if with_steer else 1
            assert take_back_undispatched_steers(agent, messages) == expected_taken
            assert agent.steer_evidence("adm-r") is None
            assert agent.withdraw_steer("adm-r") is True
            if with_steer:
                assert agent.steer_evidence("adm-s") is None
                assert agent.withdraw_steer("adm-s") is True
        finally:
            db.close()


def test_inplace_compaction_persists_reattached_steer_after_dispatch(tmp_path):
    """In-place compaction must compute conversation_history_after_compression BEFORE reattaching
    staged steer rows so the dispatched correction is persisted to SQLite, never silently dropped."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from agent.interrupt_control import note_model_dispatch, note_model_response
    from agent.compaction.turn.preflight_flow import PreflightGateVerdict, run_preflight_compression
    from agent.voice_turn_route import spoken_steer_row

    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    try:
        agent.compression_enabled = True
        agent.steer("correction after compact", ticket="adm-ip")
        messages = [{"role": "user", "content": "start"}, spoken_steer_row(agent, agent._drain_pending_steer())]

        def _inplace_compact(msg, *args, **kwargs):
            assert len(msg) == 1  # staged steer was detached before compaction
            agent._last_compression_attempt_recorded = True
            agent._last_compression_attempt_in_place = True
            agent._persist_session(msg, [])
            return list(msg), "system"

        agent._compress_context = _inplace_compact
        verdict = PreflightGateVerdict(
            "", None, messages, "system", [], 2, 0, None, False, None, False, False, False, None,
        )
        with (
            patch("agent.compaction._feasibility.ensure_compression_feasibility_checked"),
            patch("agent.conversation_loop._maybe_grow_local_window", return_value=False),
        ):
            verdict = run_preflight_compression(
                agent, verdict, compressor=SimpleNamespace(should_compress=lambda _n: True),
                request_pressure_tokens=10000, provider_overflow_preflight=False,
                defer_preflight=lambda _n: False, moa_prepared_request=None,
                system_message="system", user_message="start",
                max_compression_attempts=3, effective_task_id=None,
                turn_compaction_guard=TurnCompactionGuard(),
            )
        note_model_dispatch(agent)
        note_model_response(agent)
        verdict.messages.append({"role": "assistant", "content": "reply"})
        agent._persist_session(verdict.messages, verdict.conversation_history)
        persisted = [r.get("content") or "" for r in db.get_messages(agent.session_id)]
        assert any("correction after compact" in c for c in persisted)
        assert "reply" in persisted
        assert agent.steer_evidence("adm-ip") == "consumed"
    finally:
        db.close()


def test_response_crossing_second_redirect_still_marks_first_correction_consumed(tmp_path):
    """When a completed model response carrying correction A crosses an arriving redirect B,
    discarding the crossed response must still record note_model_response for A without promoting B."""
    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    calls: list[str] = []

    def _model(kw):
        calls.append(str(kw["messages"]))
        if len(calls) == 1:
            return _mock_response(
                content=None,
                finish_reason="tool_calls",
                tool_calls=[SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))],
            )
        if len(calls) == 2:
            assert TRANSFER in calls[-1]
            assert agent.redirect("second correction", ticket="adm-B") is True
            return _mock_response(content="first correction received", finish_reason="stop")
        agent.interrupt("turn stalled", hard_cancel=True, tool_reason="turn liveness watchdog")
        raise InterruptedError("stall")

    _DURING_TOOL.append(lambda: agent.steer(TRANSFER, ticket="adm-A"))
    agent._interruptible_api_call = _model
    try:
        result = agent.run_conversation("do the task")
        assert len(calls) == 3 and result["interrupted"] is True
        assert "second correction" in calls[-1]
        assert turn_liveness.reconcile_steer_tickets(agent) == {
            "adm-A": "consumed",
            "adm-B": "needs_confirmation",
        }
        assert agent.steer_evidence("adm-A") == "consumed"
        assert agent.steer_evidence("adm-B") == "needs_confirmation"
        assert agent.withdraw_steer("adm-A") is False
        assert agent.withdraw_steer("adm-B") is False
    finally:
        _DURING_TOOL.clear()
        db.close()
