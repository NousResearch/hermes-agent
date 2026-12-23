"""Behaviour contracts for deferring foreground compression wait while a matching
prepared-compaction pass is still running, reusing #175172's full-wire fit guard."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.context_compressor import ContextCompressor
from agent.prepared_compaction import (
    PreparedCompaction,
    PreparedSummary,
    _PendingPass,
    _Window,
    defer_for_running_prepared,
    is_deferred_prepared_active,
    prefix_identities,
)
from agent.turn_context_compaction import CompactionOutcome, _run_preflight_passes
from run_agent import AIAgent
from tests.agent.test_413_compression import _mock_response, _new_test_agent


def _make_messages(n: int = 8) -> list[dict]:
    return [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"msg-{i}-" + ("x" * 120),
            "message_uid": f"uid-{i}",
        }
        for i in range(n)
    ]


def _make_pending(
    prepared: PreparedCompaction,
    messages: list[dict],
    session_id: str,
    *,
    release: threading.Event | None = None,
) -> tuple[_PendingPass, threading.Thread]:
    end = max(2, len(messages) - 2)
    win = _Window(session_id, 0, end, prefix_identities(messages, end))
    pending = _PendingPass(win)
    with prepared._lock:
        prepared._pending = pending

    def _worker() -> None:
        if release is not None:
            release.wait(timeout=5.0)
        if pending.cancelled.is_set():
            pending.done.set()
            return
        summary = PreparedSummary(
            session_id=session_id,
            compress_start=0,
            compress_end=end,
            identities=win.identities,
            summary="prepared-summary",
            body="prepared-summary",
        )
        with prepared._lock:
            if prepared._pending is pending:
                prepared._pending = None
                prepared._entry = summary
            pending.result = summary
            pending.done.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return pending, thread


def _preflight_agent(
    *,
    sid: str = "sess-1",
    context_length: int | None = 10_000,
    threshold_tokens: int = 5_000,
    max_tokens: int | None = 2_000,
):
    comp = ContextCompressor(model="test-model", threshold_percent=0.50)
    comp.context_length = context_length
    comp.threshold_tokens = threshold_tokens
    comp._session_id = sid
    prepared = PreparedCompaction()
    comp._prepared = prepared
    calls = {"compress": 0}

    def _compress(messages, system_message, *, approx_tokens=0, task_id="", trigger=""):
        calls["compress"] += 1
        taken = prepared.take(messages, comp._session_id, 0, eligible=True)
        if taken is not None:
            return [{"role": "assistant", "content": taken.summary}] + list(messages[taken.compress_end:]), system_message
        return [{"role": "assistant", "content": "inline-summary"}] + list(messages[-2:]), system_message

    agent = SimpleNamespace(
        model="test-model",
        session_id=sid,
        max_tokens=max_tokens,
        max_compression_attempts=1,
        context_compressor=comp,
        tools=[],
        _compress_context=_compress,
        _emit_status=lambda _m: None,
        _interrupt_requested=False,
        _compression_skipped_due_to_lock=False,
        _requested_output_cap_from_api_kwargs=AIAgent._requested_output_cap_from_api_kwargs,
    )
    return agent, comp, prepared, calls


def test_inflight_fitting_turn_defers_without_lock_and_next_turn_adopts():
    msgs = _make_messages(8)
    agent, comp, prepared, calls = _preflight_agent()
    release = threading.Event()
    pending, thread = _make_pending(prepared, msgs, "sess-1", release=release)

    out1 = CompactionOutcome(
        messages=list(msgs), conversation_history=list(msgs),
        active_system_prompt="sys", current_turn_user_idx=None,
    )
    t0 = time.monotonic()
    _run_preflight_passes(agent, out1, comp, 6_000, "sys", "t1")
    elapsed = time.monotonic() - t0

    assert elapsed < 0.2
    assert calls["compress"] == 0
    assert not out1.compressed
    assert is_deferred_prepared_active(agent)
    assert prepared.is_pass_running(pending)

    # Background pass completes; Turn 2 splices ready summary and preserves new user message.
    release.set()
    thread.join(timeout=5.0)
    assert not is_deferred_prepared_active(agent)

    msgs2 = list(out1.messages) + [{"role": "user", "content": "turn2-user", "message_uid": "uid-t2"}]
    out2 = CompactionOutcome(
        messages=msgs2, conversation_history=list(msgs2),
        active_system_prompt="sys", current_turn_user_idx=None,
    )
    _run_preflight_passes(agent, out2, comp, 6_500, "sys", "t2")
    assert calls["compress"] == 1
    assert out2.messages[0]["content"] == "prepared-summary"
    assert any(m.get("content") == "turn2-user" for m in out2.messages)


def test_preflight_nofit_unknown_window_and_overflow_fail_closed():
    msgs = _make_messages(8)
    agent, _comp, prepared, _calls = _preflight_agent(context_length=10_000, max_tokens=2_000)
    release = threading.Event()
    _pending, thread = _make_pending(prepared, msgs, "sess-1", release=release)
    try:
        # 8_500 + 2_000 reserve = 10_500 > 10_000 -> must NOT defer
        assert not defer_for_running_prepared(agent, msgs, 8_500)
        # Provider-proven overflow -> must NOT defer
        assert not defer_for_running_prepared(agent, msgs, 6_000, provider_overflow=True)
        # Unknown window -> must NOT defer
        agent.context_compressor = SimpleNamespace(
            context_length=None,
            _session_id="sess-1",
            _prepared=prepared,
        )
        assert not defer_for_running_prepared(agent, msgs, 6_000)
    finally:
        release.set()
        thread.join(timeout=5.0)


def test_changed_owner_cancelled_pass_and_restart_never_defer():
    msgs = _make_messages(8)
    agent, comp, prepared, _calls = _preflight_agent()
    release = threading.Event()
    pending, thread = _make_pending(prepared, msgs, "sess-1", release=release)
    try:
        # Owner/session rotates
        comp._session_id = "sess-2"
        agent.session_id = "sess-2"
        assert not defer_for_running_prepared(agent, msgs, 6_000)

        # Restore owner, then cancel pass
        comp._session_id = "sess-1"
        agent.session_id = "sess-1"
        pending.cancel("host_cancelled")
        assert not defer_for_running_prepared(agent, msgs, 6_000)

        # Fresh PreparedCompaction after restart has no running pass
        comp._prepared = PreparedCompaction()
        assert not defer_for_running_prepared(agent, msgs, 6_000)
    finally:
        release.set()
        thread.join(timeout=5.0)


def test_wire_unfit_extra_body_reserve_refused_before_send_effects():
    """Reuses #175172 full-wire guard: middleware extra_body.max_tokens pushing payload
    over window must raise RequestDeferred before record_attempt_sent / warming / pre_api_request."""
    agent = _new_test_agent()
    agent.session_id = "test-prep-wire"
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 50_000
    agent.context_compressor._session_id = "test-prep-wire"
    agent.max_tokens = 4_096

    prepared = PreparedCompaction()
    agent.context_compressor._prepared = prepared
    msgs = _make_messages(4)
    release = threading.Event()
    pending, thread = _make_pending(prepared, msgs, "test-prep-wire", release=release)
    agent._deferred_prepared_pass = ("test-prep-wire", pending)

    create = agent.client.chat.completions.create
    create.return_value = _mock_response(content="ok", finish_reason="stop")
    hooks: list[str] = []

    def _inject_large_reserve(payload, **_kw):
        mutated = dict(payload)
        mutated["extra_body"] = {"max_tokens": 100_000}
        return SimpleNamespace(payload=mutated, original_payload=payload, trace=[])

    try:
        with (
            patch.object(agent, "_persist_session") as persist,
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch("hermes_cli.middleware.apply_llm_request_middleware", side_effect=_inject_large_reserve),
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch("hermes_cli.lifecycle.invoke_hook", side_effect=lambda name, **kw: hooks.append(name) or []),
            patch("agent.prompt_cache_clock.record_attempt_sent") as recorded,
            patch("agent.turn_api_request.start_in_flight_prompt_cache_warming") as warming,
        ):
            result = agent.run_conversation("hello")
    finally:
        release.set()
        thread.join(timeout=5.0)

    create.assert_not_called()
    assert result["compression_deferred"] and not result["failed"]
    assert result["api_calls"] == 0
    assert "pre_api_request" not in hooks
    recorded.assert_not_called()
    warming.assert_not_called()
    persist.assert_called()


def test_expired_deferred_pass_does_not_refuse_as_busy():
    """expired-deferred-holder: once the running prepared pass completes, the marker
    auto-expires so subsequent requests are not refused as busy."""
    agent = _new_test_agent()
    agent.session_id = "test-prep-exp"
    agent.context_compressor._session_id = "test-prep-exp"
    prepared = PreparedCompaction()
    agent.context_compressor._prepared = prepared
    msgs = _make_messages(4)
    release = threading.Event()
    pending, thread = _make_pending(prepared, msgs, "test-prep-exp", release=release)
    agent._deferred_prepared_pass = ("test-prep-exp", pending)

    assert is_deferred_prepared_active(agent)
    release.set()
    thread.join(timeout=5.0)
    assert not is_deferred_prepared_active(agent)
    assert getattr(agent, "_deferred_prepared_pass", None) is None


def test_no_duplicate_billing_while_pass_running():
    """Calling maybe_prepare while a pass is already running starts zero additional passes."""
    msgs = _make_messages(8)
    agent, comp, prepared, _calls = _preflight_agent()
    comp.last_prompt_tokens = 4_900
    release = threading.Event()
    pending, thread = _make_pending(prepared, msgs, "sess-1", release=release)
    try:
        assert defer_for_running_prepared(agent, msgs, 6_000)
        # While pending is still running, maybe_prepare must not spawn a second pass.
        assert prepared.maybe_prepare(agent, comp, msgs, "turn_end") is None
        assert prepared.is_pass_running(pending)
    finally:
        release.set()
        thread.join(timeout=5.0)
