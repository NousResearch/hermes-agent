"""Regression test for #48879.

When a turn is interrupted via ``/stop`` right after a tool completes — but
before the assistant streams any final text — the transcript tail is a raw
``tool`` message. Persisting that tail unmodified means the next user message
lands as ``... tool → user``, a role-alternation violation that strict
providers (Gemini, Claude) react to by hallucinating a continuation of the
user's message before transitioning into the assistant persona.

``finalize_turn`` closes the tool-call sequence on interrupt by appending a
synthetic ``assistant`` message before persistence. ``final_response`` is
typically empty on an interrupt, so the placeholder text is used rather than
an empty-content assistant turn. The synthetic row is hidden from the user
(``content=""`` + ``display_kind="hidden"``); the placeholder lives in the
``api_content`` sidecar, substituted at API-build time for the LLM.
"""


from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
from agent.turn_finalizer import finalize_turn


class _StubBudget:
    used = 1
    max_total = 90
    remaining = 89


class _StubCompressor:
    last_prompt_tokens = 0


class _StubAgent:
    """Minimal agent surface that ``finalize_turn`` reads from."""

    _last_persistence_error_cause: str | None

    def __init__(self):
        self.max_iterations = 90
        self.iteration_budget = _StubBudget()
        self.context_compressor = _StubCompressor()
        self.model = "stub/model"
        self.provider = "stub"
        self.base_url = "http://stub"
        self.session_id = "sess-1"
        self.quiet_mode = True
        self.platform = "cli"
        self._interrupt_requested = False
        self._interrupt_message = None
        self._tool_guardrail_halt_decision = None
        self._response_was_previewed = False
        self._skill_nudge_interval = 0
        self._iters_since_skill = 0
        for attr in (
            "session_input_tokens",
            "session_output_tokens",
            "session_cache_read_tokens",
            "session_cache_write_tokens",
            "session_reasoning_tokens",
            "session_prompt_tokens",
            "session_completion_tokens",
            "session_total_tokens",
            "session_estimated_cost_usd",
        ):
            setattr(self, attr, 0)
        self.session_cost_status = "ok"
        self.session_cost_source = "stub"
        self.persisted_messages = None
        # #95514 stream-recovery state read by the finalizer; None on a clean stub.
        self._current_streamed_assistant_text: str | None = None

    # --- fallible cleanup surfaces (all succeed here) ------------------
    def _save_trajectory(self, *a, **k):
        pass

    def _cleanup_task_resources(self, *a, **k):
        pass

    def _drop_trailing_empty_response_scaffolding(self, messages):
        # A clean interrupt sets no empty-response scaffolding flags, so
        # the real method returns early and leaves the tool tail in place.
        # Model that here as a no-op.
        pass

    def _persist_session(self, messages, conversation_history):
        # Snapshot the role sequence at the moment of persistence.
        self.persisted_messages = [dict(m) for m in messages]

    # --- harmless no-ops ------------------------------------------------
    def _fire_turn_finishing(self):
        pass

    def _emit_status(self, *a, **k):
        pass

    def _safe_print(self, *a, **k):
        pass


    def _turn_completion_explainer_enabled(self):
        return False

    def _drain_pending_steer(self):
        return None

    def clear_interrupt(self):
        pass

    def _sync_external_memory_for_turn(self, **k):
        pass


def _interrupted_tool_tail():
    """A transcript interrupted after a successful tool, before any
    assistant text — the exact #48879 shape."""
    return [
        {"role": "user", "content": "edit the file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "patch", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok edited"},
    ]


def _finalize(agent, messages, *, interrupted, final_response=None):
    return finalize_turn(
        agent,
        final_response=final_response,
        api_call_count=1,
        interrupted=interrupted,
        failed=False,
        messages=messages,
        conversation_history=None,
        effective_task_id="task-1",
        turn_id="turn-1",
        user_message="edit the file",
        original_user_message="edit the file",
        _should_review_memory=False,
        _turn_exit_reason="interrupted_by_user",
    )


def _assert_no_tool_then_user(messages):
    for i in range(len(messages) - 1):
        if messages[i].get("role") == "tool":
            assert messages[i + 1].get("role") != "user", (
                f"role-alternation violation: tool → user at index {i}"
            )


def test_interrupt_after_tool_closes_sequence_with_placeholder():
    agent = _StubAgent()
    messages = _interrupted_tool_tail()
    _finalize(agent, messages, interrupted=True, final_response=None)

    # Tail must now be an assistant message, not a raw tool result.
    assert messages[-1]["role"] == "assistant"
    # Hidden from user: content intentionally empty, display_kind marks it
    # hidden; placeholder lives in api_content (LLM sees it via sidecar).
    assert messages[-1]["content"] == ""
    assert messages[-1]["display_kind"] == "hidden"
    assert messages[-1]["api_content"] == _INTERRUPTED_PLACEHOLDER

    # The persisted snapshot is alternation-safe: appending a new user
    # message would follow an assistant, not an orphan tool.
    assert agent.persisted_messages is not None
    assert agent.persisted_messages[-1]["role"] == "assistant"
    follow_on = agent.persisted_messages + [{"role": "user", "content": "forget it"}]
    _assert_no_tool_then_user(follow_on)






def test_interrupt_without_tool_tail_adds_nothing():
    # Interrupt while the tail is already an assistant/user message: no
    # synthetic close needed.
    agent = _StubAgent()
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "partial reply"},
    ]
    before = len(messages)
    _finalize(agent, messages, interrupted=True, final_response="partial reply")
    assert len(messages) == before
    assert messages[-1]["role"] == "assistant"


def test_interrupted_turn_with_diagnostic_text_is_not_completed():
    """An interrupt mid-call leaves a diagnostic ``final_response`` ("Operation interrupted:
    waiting for model response"); the result must still say ``completed=False`` like the
    sibling producers (turn_recovery, codex_runtime) — the gateway stream gate and the API run
    status trust that flag (#111770)."""
    agent = _StubAgent()
    result = _finalize(
        agent, [{"role": "user", "content": "hi"}], interrupted=True,
        final_response="Operation interrupted: waiting for model response (0.1s elapsed).",
    )
    assert result["interrupted"] is True
    assert result["completed"] is False
    assert result["failed"] is False


def test_budget_summary_interrupt_wall_names_system_producer():
    """#126748: the finalizer's budget-summary interrupt wall names the recorded producer
    (lease loss, liveness watchdog, …) instead of a bare timer; the stable prefix stays
    byte-identical for the ACP/TUI/gateway sentinel suppression."""
    import logging
    from types import SimpleNamespace

    from agent.turn_finalizer import _resolve_budget_fallback

    def _raise_interrupted(*_a, **_k):
        raise InterruptedError()

    agent = SimpleNamespace(
        max_iterations=1,
        iteration_budget=SimpleNamespace(remaining=0),
        quiet_mode=True,
        _tool_interrupt_reason="turn liveness watchdog",
        _emit_diagnostic_status=lambda *a, **k: None,
        _safe_print=lambda *a, **k: None,
        _handle_max_iterations=_raise_interrupted,
    )
    final_response, exit_reason, _preserved, interrupted = _resolve_budget_fallback(
        agent, final_response=None, api_call_count=1, interrupted=False, failed=False,
        messages=[{"role": "user", "content": "hi"}], _turn_exit_reason="unknown",
        _pending_verification_response=None, _pending_verification_response_previewed=False,
        logger=logging.getLogger("test"),
    )

    assert interrupted is True
    assert exit_reason == "interrupted_during_api_call(turn_liveness_watchdog)"
    assert final_response.startswith("Operation interrupted: waiting for model response (")
    assert final_response.endswith("elapsed, cause: turn liveness watchdog).")


def _pending_tool_result_tail():
    """A non-interrupted turn that fell out of the loop after a tool result, with no
    follow-up assistant text — the #55316/#54756 "silent stop" shape."""
    return [
        {"role": "user", "content": "summarize the log"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "log output"},
    ]


def test_non_interrupted_tool_tail_gets_visible_close():
    """A turn that stops on a tool tail WITHOUT an interrupt must not return a silent,
    ready-looking result: the finalizer fails the turn, mints the ``pending_tool_result``
    exit reason, and persists a visible assistant close so the durable transcript does
    not end at a raw ``tool`` row (#55316, #54756)."""
    agent = _StubAgent()
    messages = _pending_tool_result_tail()
    result = _finalize(agent, messages, interrupted=False, final_response=None)

    assert result["turn_exit_reason"] == "pending_tool_result"
    assert result["failed"] is True
    assert result["completed"] is False
    assert result["final_response"].strip()
    # The durable tail is an assistant row, not the raw tool result.
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"].strip()
    assert agent.persisted_messages is not None
    assert agent.persisted_messages[-1]["role"] == "assistant"
    follow_on = agent.persisted_messages + [{"role": "user", "content": "continue"}]
    _assert_no_tool_then_user(follow_on)


def test_tool_tail_preserves_incremental_persistence_failure():
    """A failed result append already has a cause; the silent-tail close must keep it."""
    agent = _StubAgent()
    agent._last_persistence_error_cause = "locked"
    result = finalize_turn(
        agent,
        final_response="",
        api_call_count=1,
        interrupted=False,
        failed=True,
        messages=_pending_tool_result_tail(),
        conversation_history=None,
        effective_task_id="task-1",
        turn_id="turn-1",
        user_message="edit the file",
        original_user_message="edit the file",
        _should_review_memory=False,
        _turn_exit_reason="session_persistence_failed",
    )

    assert result["failed"] is True
    assert result["completed"] is False
    assert result["turn_exit_reason"] == "session_persistence_failed"
    assert result["failure_reason"] == "session_persistence_failed:locked"


def test_tool_tail_with_streamed_text_is_recovered_not_marked_pending():
    """A turn whose stream already delivered text is #95514's stream-recovery case; the
    ``pending_tool_result`` close must not fire over it."""
    agent = _StubAgent()
    agent._current_streamed_assistant_text = "Here is the summary you asked for."
    messages = _pending_tool_result_tail()
    result = _finalize(agent, messages, interrupted=False, final_response=None)

    assert result["turn_exit_reason"] != "pending_tool_result"
    assert result["final_response"] == "Here is the summary you asked for."
    assert messages[-1]["role"] == "assistant"


def test_tool_tail_with_non_tool_last_role_is_untouched():
    """Only the tool-tail shape triggers the close; a plain user-tail turn keeps its
    existing exit reason."""
    agent = _StubAgent()
    result = _finalize(
        agent, [{"role": "user", "content": "hi"}], interrupted=False, final_response=None,
    )
    assert result["turn_exit_reason"] == "interrupted_by_user"  # unchanged passthrough
    assert result["failed"] is False
