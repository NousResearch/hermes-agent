"""Behaviour contracts for deferring foreground compression wait while a matching
prepared-compaction pass is still running, reusing #175172's full-wire fit guard."""
from __future__ import annotations

from agent.compaction.turn.preflight_flow import TurnCompactionGuard
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.modes import prepared as pc
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough
from agent.compaction.modes.prepared import (
    PreparedCompaction,
    PreparedSummary,
    _PendingPass,
    _Window,
    defer_for_running_prepared,
    has_deferred_prepared_guard,
    is_deferred_prepared_active,
    note_output_reserve,
    prefix_identities,
)
from agent.compaction.turn.preflight_flow import compress_after_tool_results
from run_agent import AIAgent
from tests.waiting import wait_until


def _messages(n: int = 24) -> list[dict]:
    out = [{"role": "system", "content": "You are helpful."}]
    for i in range(n):
        out.append({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"history-msg-{i}-" + ("alpha beta gamma delta " * 35),
            "message_uid": f"uid-{i}",
        })
    return out


def _loop_response(prompt_tokens: int, content: str = "ok") -> SimpleNamespace:
    msg = SimpleNamespace(content=content, tool_calls=None, reasoning=None, reasoning_content=None)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=20,
        total_tokens=prompt_tokens + 20,
        prompt_tokens_details=None,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="stop")],
        usage=usage,
        model="test-model",
    )


def _new_real_agent(
    tmp_path: Path,
    monkeypatch,
    *,
    context_length: int,
    threshold_tokens: int,
    max_tokens: int = 1024,
    **route,
):
    hh = tmp_path / "hermes_home"
    hh.mkdir(exist_ok=True)
    (hh / "config.yaml").write_text(
        "compression:\n  enabled: true\n  prepare_ahead: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(hh))
    tool_defs = [{
        "type": "function",
        "function": {"name": "web_search", "description": "search", "parameters": {"type": "object", "properties": {}}},
    }]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=tool_defs),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(**{
            "api_key": "test-key-1234567890",
            "base_url": "https://openrouter.ai/api/v1",
            "quiet_mode": True,
            "skip_context_files": True,
            "skip_memory": True,
            **route,
        })
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.save_trajectories = False
    agent.max_tokens = max_tokens
    cc = agent.context_compressor
    assert isinstance(cc.prepared_compaction, PreparedCompaction)
    cc.context_length = context_length
    cc.threshold_tokens = threshold_tokens
    cc.tail_token_budget = 600
    return agent, cc


def _seed_running_worker(agent, cc, base_msgs: list[dict], *, prompt_tokens: int):
    worker_started = threading.Event()
    allow_finish = threading.Event()
    summaries: list[bool] = []

    def summarise(turns, focus_topic=None, **_):
        on_worker = threading.current_thread().name == "compaction-prepare"
        if on_worker:
            worker_started.set()
            allow_finish.wait(timeout=10.0)
        summaries.append(on_worker)
        return cc._with_summary_prefix(f"REAL-PREPARED-SUMMARY({len(turns)})")

    cc._generate_summary = summarise
    agent.client.chat.completions.create.side_effect = [
        _loop_response(prompt_tokens=prompt_tokens, content="turn0-done"),
    ]
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        res0 = agent.run_conversation("turn 0 seed", conversation_history=base_msgs[1:])
    assert res0["completed"]
    assert worker_started.wait(timeout=5.0), "production compaction-prepare worker never started"
    assert cc.prepared_compaction._pending is not None
    return res0, allow_finish, summaries


def _make_pending(
    cc: ContextCompressor,
    messages: list[dict],
    session_id: str,
    *,
    release: threading.Event | None = None,
) -> tuple[_PendingPass, threading.Thread]:
    prepared = cc.prepared_compaction
    assert isinstance(prepared, PreparedCompaction)
    working, _pruned, start, end = cc._plan_compaction_window(messages)
    win = _Window(session_id, start, end, prefix_identities(working, end))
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
            compress_start=start,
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


def test_real_agent_matching_turn_bypasses_and_next_turn_adopts(tmp_path, monkeypatch):
    """Real AIAgent + real PreparedCompaction worker: fitting Turn 1 reaches provider while
    worker is still blocked; Turn 2 splices the ready summary with zero duplicate billing."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=threshold * 3, threshold_tokens=threshold, max_tokens=1024,
    )
    res0, allow_finish, summaries = _seed_running_worker(agent, cc, base_msgs, prompt_tokens=threshold + 200)

    t1_seen: dict[str, bool] = {}

    def _turn1_provider(**kwargs):
        t1_seen["worker_still_blocked"] = (
            not allow_finish.is_set() and cc.prepared_compaction._pending is not None
        )
        t1_seen["has_summary"] = any(
            COMPRESSED_SUMMARY_METADATA_KEY in m or "REAL-PREPARED-SUMMARY" in str(m.get("content", ""))
            for m in kwargs.get("messages", [])
        )
        return _loop_response(prompt_tokens=threshold + 500, content="turn1-done")

    agent.client.chat.completions.create.side_effect = _turn1_provider
    try:
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            res1 = agent.run_conversation("turn 1 fits " + ("payload " * 1200), conversation_history=res0["messages"])
        assert res1["completed"]
        assert t1_seen["worker_still_blocked"] is True
        assert t1_seen["has_summary"] is False
    finally:
        allow_finish.set()

    wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker to finish")
    assert not is_deferred_prepared_active(agent)

    t2_seen: dict[str, bool] = {}

    def _turn2_provider(**kwargs):
        msgs = kwargs.get("messages", [])
        t2_seen["has_prepared_summary"] = any("REAL-PREPARED-SUMMARY" in str(m.get("content", "")) for m in msgs)
        t2_seen["has_turn2_user"] = any("turn 2 adopt" in str(m.get("content", "")) for m in msgs)
        return _loop_response(prompt_tokens=1500, content="turn2-done")

    agent.client.chat.completions.create.side_effect = _turn2_provider
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        res2 = agent.run_conversation("turn 2 adopt", conversation_history=res1["messages"])

    assert res2["completed"]
    assert t2_seen["has_prepared_summary"] is True
    assert t2_seen["has_turn2_user"] is True
    assert summaries == [True], "exactly one background summary pass (no inline fallback or duplicate billing)"


def test_real_agent_wire_unfit_extra_body_refused_before_send_effects(tmp_path, monkeypatch):
    """Real AIAgent + real PreparedCompaction worker: middleware extra_body.max_tokens pushing
    assembled request over window raises RequestDeferred before any send side effect."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    context_length = threshold * 3
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=context_length, threshold_tokens=threshold, max_tokens=1024,
    )
    res0, allow_finish, _summaries = _seed_running_worker(agent, cc, base_msgs, prompt_tokens=threshold + 200)

    hooks: list[str] = []

    def _inject_large_reserve(payload, **_kw):
        mutated = dict(payload)
        mutated["extra_body"] = {"max_tokens": context_length}
        return SimpleNamespace(payload=mutated, original_payload=payload, trace=[])

    agent.client.chat.completions.create.side_effect = AssertionError("provider must not be called for unfit wire")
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
            res1 = agent.run_conversation(
                "turn 1 wire unfit " + ("payload " * 1200), conversation_history=res0["messages"],
            )
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")

    assert res1["compression_deferred"] and not res1["failed"]
    assert res1["api_calls"] == 0
    assert "pre_api_request" not in hooks
    recorded.assert_not_called()
    warming.assert_not_called()
    persist.assert_called()


def test_real_agent_preflight_nofit_never_sends_unfit_to_provider(tmp_path, monkeypatch):
    """Real AIAgent + real PreparedCompaction worker: when Turn 1 + max_tokens reserve exceeds
    context_length, preflight does NOT bypass to the fake provider."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=threshold + 1650, threshold_tokens=threshold, max_tokens=1024,
    )
    res0, allow_finish, _summaries = _seed_running_worker(agent, cc, base_msgs, prompt_tokens=threshold + 200)

    provider_called = False

    def _provider(**kwargs):
        nonlocal provider_called
        provider_called = True
        return _loop_response(prompt_tokens=2000, content="ok")

    agent.client.chat.completions.create.side_effect = _provider
    try:
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            allow_finish.set()
            agent.run_conversation("turn 1 nofit " + ("payload " * 750), conversation_history=res0["messages"])
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")

    assert not provider_called


def test_real_agent_below_threshold_turn_never_arms_marker(tmp_path, monkeypatch):
    """A below-threshold turn while a prepared pass is running must NOT arm _deferred_prepared_pass
    and must NOT be refused by the wire guard."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.25)
    band_floor = int(threshold * (1 - pc.PREPARE_BAND_RATIO))
    context_length = threshold * 3
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=context_length, threshold_tokens=threshold, max_tokens=1024,
    )
    res0, allow_finish, _summaries = _seed_running_worker(agent, cc, base_msgs, prompt_tokens=band_floor + 50)

    def _inject_large_reserve(payload, **_kw):
        mutated = dict(payload)
        mutated["extra_body"] = {"max_tokens": context_length}
        return SimpleNamespace(payload=mutated, original_payload=payload, trace=[])

    agent.client.chat.completions.create.side_effect = [
        _loop_response(prompt_tokens=band_floor + 100, content="below-threshold-ok"),
    ]
    try:
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch("hermes_cli.middleware.apply_llm_request_middleware", side_effect=_inject_large_reserve),
        ):
            res1 = agent.run_conversation("short msg", conversation_history=res0["messages"])
        assert res1["completed"] and res1["final_response"] == "below-threshold-ok"
        assert not res1.get("compression_deferred")
        assert not is_deferred_prepared_active(agent)
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")


def test_head_moved_owner_changed_cancelled_overflow_and_unknown_window_fail_closed(tmp_path, monkeypatch):
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=threshold * 3, threshold_tokens=threshold, max_tokens=1024,
    )
    cc._session_id = "sess-1"
    agent.session_id = "sess-1"
    note_output_reserve(agent, 1024)
    release = threading.Event()
    pending, thread = _make_pending(cc, base_msgs, "sess-1", release=release)
    try:
        # Sanity: matching pass + fitting tokens defers.
        assert defer_for_running_prepared(agent, base_msgs, threshold + 200)
        assert is_deferred_prepared_active(agent)

        # Head moved: inserting a leading user message shifts planned start -> must NOT defer.
        shifted = [base_msgs[0], {"role": "user", "content": "new-head", "message_uid": "u-head"}] + base_msgs[1:]
        assert not defer_for_running_prepared(agent, shifted, threshold + 200)

        # Provider overflow -> must NOT defer.
        assert not defer_for_running_prepared(agent, base_msgs, threshold + 200, provider_overflow=True)

        # Owner/session rotated -> must NOT defer.
        cc._session_id = "sess-2"
        agent.session_id = "sess-2"
        assert not defer_for_running_prepared(agent, base_msgs, threshold + 200)
        cc._session_id = "sess-1"
        agent.session_id = "sess-1"

        # Unknown window -> must NOT defer.
        orig_cc = agent.context_compressor
        agent.context_compressor = SimpleNamespace(
            context_length=None,
            _session_id="sess-1",
            prepared_compaction=orig_cc.prepared_compaction,
            _plan_compaction_window=orig_cc._plan_compaction_window,
        )
        assert not defer_for_running_prepared(agent, base_msgs, threshold + 200)
        agent.context_compressor = orig_cc

        # Cancelled pass -> must NOT defer.
        pending.cancel("host_cancelled")
        assert not defer_for_running_prepared(agent, base_msgs, threshold + 200)

        # Restart fresh PreparedCompaction -> must NOT defer.
        cc.prepared_compaction = PreparedCompaction()
        assert not defer_for_running_prepared(agent, base_msgs, threshold + 200)
    finally:
        release.set()
        thread.join(timeout=5.0)


@pytest.mark.parametrize(("warm", "read", "guard"), [
    (True, 8000, ""),
    (True, 7875, ""),  # exactly 75% of the projected 10,500 tokens
    (True, 7874, ""),
    (False, 8000, ""),
    (True, None, ""),
    (True, 8000, "window"),
    (True, 8000, "checkpoint"),
    (True, 8000, "stop"),
    (True, 8000, "staged"),
    (True, 8000, "projection"),
])
def test_tool_jump_compacts_inline_and_starts_no_background_pass(tmp_path, monkeypatch, warm, read, guard):
    """A tool result jumped the request over the threshold. However warm the cache and however much of the
    last prompt it read, sending the whole history while a fresh background pass runs is not admitted: the
    turn compacts inline (unless local projection already absorbed the jump) and no pass starts."""
    agent, cc = _new_real_agent(tmp_path, monkeypatch, context_length=30000, threshold_tokens=10000)
    cc._session_id = agent.session_id = "jump"
    cc.last_prompt_tokens = 8200
    agent._last_turn_usage = {"prompt_tokens": 8200, "cache_read_tokens": read}
    agent.compression_checkpoint_required = guard == "checkpoint"
    agent._interrupt_requested = guard == "stop"
    note_output_reserve(agent, 20000 if guard == "window" else 1024)
    msgs = _messages(36)
    if guard == "staged":
        agent._steer_undispatched_rows = [(1, msgs[-1], [])]
    started = threading.Event()

    def generate(*args, **kwargs):
        started.set()
        return cc._with_summary_prefix("prepared jump")

    monkeypatch.setattr(cc, "_generate_summary", generate)
    monkeypatch.setattr("agent.prompt_cache_clock.cache_window", lambda _: {"guaranteed_until": 1e12 if warm else 0})
    monkeypatch.setattr("agent.compaction.context_accounting.anchored_context_tokens", lambda *_: 10500)
    monkeypatch.setattr("agent.compaction.turn.preflight_flow._project_instead_of_summary",
                        lambda *_a, **_kw: list(msgs) if guard == "projection" else msgs)
    inline = MagicMock(return_value=(msgs, "sys"))
    agent._compress_context = inline
    verdict = compress_after_tool_results(
        agent, messages=msgs, system_message="sys", user_message="run tool", active_system_prompt="sys",
        conversation_history=list(msgs), compression_attempts=0, max_compression_attempts=3,
        final_response=None, turn_exit_reason="", current_turn_user_idx=35,
        effective_task_id="jump", turn_compaction_guard=TurnCompactionGuard(),
    )
    assert not is_deferred_prepared_active(agent)
    assert inline.call_count == int(guard != "projection")
    assert verdict.compression_attempts == inline.call_count
    assert cc.prepared_compaction._pending is None
    assert not started.is_set()


@pytest.mark.parametrize("overflow", [None, "system", "prefill", "ephemeral"])
def test_post_tool_path_defers_when_matching_pass_running(tmp_path, monkeypatch, overflow):
    """compress_after_tool_results defers synchronous compression while a matching pass runs."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 0.9)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=threshold * 3, threshold_tokens=threshold, max_tokens=1024,
    )
    # Isolate scheduling from local projection, which can independently avoid a summary.
    monkeypatch.setattr("agent.compaction.turn.preflight_flow._project_instead_of_summary",
                        lambda _agent, _cc, messages, *_a, **_kw: messages)
    large = "context " * 4500
    if overflow == "prefill":
        agent.prefill_messages = [{"role": "user", "content": large}]
    if overflow == "ephemeral":
        agent.ephemeral_system_prompt = large
    cc._session_id = "sess-pt"
    agent.session_id = "sess-pt"
    note_output_reserve(agent, 1024)
    release = threading.Event()
    _pending, thread = _make_pending(cc, base_msgs, "sess-pt", release=release)
    compress_calls = 0

    def _fail_compress(*_a, **_kw):
        nonlocal compress_calls
        compress_calls += 1
        return base_msgs, "sys"

    agent._compress_context = _fail_compress
    try:
        with (
            patch.object(agent, "_warn_context_overflow_blocked") as warn_blocked,
            patch("agent.compaction.turn.preflight_flow._proactive_tool_result_prune") as proactive_prune,
        ):
            verdict = compress_after_tool_results(
                agent,
                messages=list(base_msgs),
                system_message="You are helpful.",
                user_message="run tool",
                active_system_prompt=large if overflow == "system" else "You are helpful.",
                conversation_history=list(base_msgs),
                compression_attempts=0,
                max_compression_attempts=3,
                final_response=None,
                turn_exit_reason="",
                current_turn_user_idx=1,
                effective_task_id="t1", turn_compaction_guard=TurnCompactionGuard(),
            )
        assert not verdict.end_turn
        assert verdict.compression_attempts == compress_calls == int(overflow is not None)
        assert len(verdict.messages) == len(base_msgs)
        assert is_deferred_prepared_active(agent) is (overflow is None)
        warn_blocked.assert_not_called()
        proactive_prune.assert_not_called()
    finally:
        release.set()
        thread.join(timeout=5.0)


def test_expired_deferred_pass_keeps_retry_guard_until_next_preflight(tmp_path, monkeypatch):
    """If the background pass finishes after preflight deferral but before build_request_payload
    (or mid-retry), THIS retry cycle still keeps its wire fit obligation, and the next preflight
    clears it so expired-deferred-holder never refuses subsequent iterations as busy."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=threshold * 3, threshold_tokens=threshold, max_tokens=1024,
    )
    cc._session_id = "sess-exp"
    agent.session_id = "sess-exp"
    note_output_reserve(agent, 1024)
    release = threading.Event()
    _pending, thread = _make_pending(cc, base_msgs, "sess-exp", release=release)
    assert defer_for_running_prepared(agent, base_msgs, threshold + 200)
    assert is_deferred_prepared_active(agent)
    release.set()
    thread.join(timeout=5.0)
    # Guard stays active across multiple build_request_payload retries within the same cycle.
    assert has_deferred_prepared_guard(agent) is True
    assert has_deferred_prepared_guard(agent) is True
    assert not is_deferred_prepared_active(agent)
    assert getattr(agent, "_deferred_prepared_pass", None) is None


def test_real_agent_wire_unfit_on_retry_refused_before_second_send(tmp_path, monkeypatch):
    """Attempt 1 fits and hits a transient provider error; retry 2 middleware expands
    extra_body.max_tokens over window -> RequestDeferred refuses retry 2 before send."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    context_length = threshold * 3
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=context_length, threshold_tokens=threshold, max_tokens=1024,
    )
    res0, allow_finish, _summaries = _seed_running_worker(agent, cc, base_msgs, prompt_tokens=threshold + 200)

    mw_calls = 0

    def _expand_on_retry(payload, **_kw):
        nonlocal mw_calls
        mw_calls += 1
        mutated = dict(payload)
        if mw_calls >= 2:
            mutated["extra_body"] = {"max_tokens": context_length}
        return SimpleNamespace(payload=mutated, original_payload=payload, trace=[])

    provider_calls = 0

    def _fail_once(**_kwargs):
        nonlocal provider_calls
        provider_calls += 1
        raise ConnectionError("transient network hiccup")

    agent.client.chat.completions.create.side_effect = _fail_once
    try:
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch("hermes_cli.middleware.apply_llm_request_middleware", side_effect=_expand_on_retry),
            patch("time.sleep"),
        ):
            res1 = agent.run_conversation(
                "turn 1 retry unfit " + ("payload " * 1200), conversation_history=res0["messages"],
            )
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")

    assert provider_calls == 1, "oversized retry attempt 2 must be refused before provider send"
    assert res1["compression_deferred"] and not res1["failed"]


def test_no_duplicate_billing_while_pass_running_with_control(tmp_path, monkeypatch):
    """Control proves maybe_prepare starts a real pass when none is pending, and starts
    zero additional passes while that pass is running."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=threshold * 3, threshold_tokens=threshold, max_tokens=1024,
    )
    cc._session_id = "sess-dup"
    agent.session_id = "sess-dup"
    note_output_reserve(agent, 1024)
    cc.last_prompt_tokens = threshold - 100
    worker_started = threading.Event()
    allow_finish = threading.Event()
    calls = 0

    def summarise(turns, focus_topic=None, **_):
        nonlocal calls
        calls += 1
        worker_started.set()
        allow_finish.wait(timeout=10.0)
        return cc._with_summary_prefix(f"Summary({len(turns)})")

    cc._generate_summary = summarise
    prepared = cc.prepared_compaction
    assert isinstance(prepared, PreparedCompaction)

    # Control: when no pass is pending, maybe_prepare DOES start one.
    t1 = prepared.maybe_prepare(agent, cc, base_msgs, "turn_end")
    assert t1 is not None
    assert worker_started.wait(timeout=5.0)
    pending = prepared._pending
    assert isinstance(pending, _PendingPass)
    try:
        # Deferral succeeds and a second maybe_prepare while pending is alive starts zero extra passes.
        assert defer_for_running_prepared(agent, base_msgs, threshold + 200)
        assert prepared.maybe_prepare(agent, cc, base_msgs, "turn_end") is None
        assert prepared.is_pass_running(pending)
    finally:
        allow_finish.set()
        t1.join(timeout=5.0)

    assert calls == 1


def _agent_on_route_with_default_cap(tmp_path, monkeypatch, *, threshold: int, room: int):
    """No configured ``max_tokens``: the provider profile fills in its own cap, as native routes do.
    The window holds the threshold, that cap and ``room`` more tokens."""
    from providers import get_provider_profile

    cap = get_provider_profile("nvidia").get_max_tokens("nvidia/test-model")
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=threshold + cap + room, threshold_tokens=threshold,
    )
    agent.provider, agent.model, agent.max_tokens = "nvidia", "nvidia/test-model", None
    agent._compression_feasibility_checked = True  # the window is smaller than any real summary model's
    return agent, cc


def _run_turn(agent, message: str, history: list[dict]) -> dict:
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation(message, conversation_history=history)


def test_default_output_cap_that_leaves_no_room_waits_for_the_pass(tmp_path, monkeypatch):
    """A route's own output cap counts before the wait is skipped: the turn takes the summary and
    completes, instead of being refused at send time and ending mid-task."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _agent_on_route_with_default_cap(tmp_path, monkeypatch, threshold=threshold, room=0)
    res0, allow_finish, summaries = _seed_running_worker(agent, cc, base_msgs, prompt_tokens=threshold + 200)

    waited_for = PreparedCompaction._await

    def _release_then_wait(self, *args, **kwargs):
        allow_finish.set()
        return waited_for(self, *args, **kwargs)

    sent: list[bool] = []

    def _provider(**kwargs):
        sent.append(any("REAL-PREPARED-SUMMARY" in str(m.get("content", "")) for m in kwargs["messages"]))
        return _loop_response(prompt_tokens=2000, content="turn1-done")

    agent.client.chat.completions.create.side_effect = _provider
    try:
        with patch.object(PreparedCompaction, "_await", _release_then_wait):
            res1 = _run_turn(agent, "turn 1", res0["messages"])
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")

    assert not res1.get("compression_deferred"), "the turn ended because its own compaction was still running"
    assert res1["completed"] and sent == [True]
    assert summaries == [True], "the running pass was reused, not written again"


def test_default_output_cap_that_fits_still_skips_the_wait(tmp_path, monkeypatch):
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _agent_on_route_with_default_cap(tmp_path, monkeypatch, threshold=threshold, room=threshold * 2)
    res0, allow_finish, _summaries = _seed_running_worker(agent, cc, base_msgs, prompt_tokens=threshold + 200)
    blocked_when_sent: list[bool] = []

    def _provider(**_kwargs):
        blocked_when_sent.append(not allow_finish.is_set())
        return _loop_response(prompt_tokens=threshold + 500, content="turn1-done")

    agent.client.chat.completions.create.side_effect = _provider
    try:
        assert _run_turn(agent, "turn 1", res0["messages"])["completed"]
        assert blocked_when_sent == [True]
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")


def _fresh_catalog_record(monkeypatch, tiers, api_key="test-key-1234567890",
                          base_url="https://chatgpt.com/backend-api/codex"):
    """The account catalog dispatch reads is fresh: projection may price the texts it finds."""
    from agent import model_metadata

    monkeypatch.setattr(tiers, "_catalogs", {})
    tiers.remember_catalog(model_metadata._codex_oauth_token_fingerprint(api_key, base_url), [{"slug": "gpt-6.3-astra"}])


@pytest.mark.parametrize("room", ["for_the_turn_context", "for_the_history_only"])
def test_codex_persistent_turn_context_counts_before_the_wait_is_skipped(tmp_path, monkeypatch, room):
    """Each Codex Persistent turn adds its own budget text when the request is built. A turn with room for it still
    skips the wait; one without takes the running summary, instead of being refused at send time."""
    from agent import codex_service_tiers as tiers
    from agent.chat_completion_helpers import estimate_request_context_tokens

    budget = {"instructions": "Work until done. " * 750, "deadline_template": "Deadline: {{ deadline }}.",
              "budget_seconds": 86400, "refresh_interval_seconds": 43200}
    monkeypatch.setattr(tiers, "persistent_messages_for_model", lambda *_a: ("Persistent text.", budget))
    _fresh_catalog_record(monkeypatch, tiers)
    base_msgs = _messages(80)  # compaction refreshes the prompt and tools: the window has to hold those
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=200_000, threshold_tokens=threshold,
        provider="openai-codex", api_mode="codex_responses", model="gpt-6.3-astra",
        base_url="https://chatgpt.com/backend-api/codex", reasoning_config={"enabled": True, "effort": "persistent"},
    )
    agent._compression_feasibility_checked = True  # the window is smaller than any real summary model's
    agent.codex_responses_native_compaction = False  # as configured; otherwise the endpoint compacts this route
    sent: list[SimpleNamespace] = []

    def _provider(kwargs):
        texts = [str(item.get("content", "")) for item in kwargs["input"]]
        tokens = estimate_request_context_tokens([kwargs["input"], kwargs["tools"]])
        sent.append(SimpleNamespace(tokens=tokens, budgets=sum("Work until done." in t for t in texts),
                                    summary=any("REAL-PREPARED-SUMMARY" in t for t in texts),
                                    waited=allow_finish.is_set()))
        answer = SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="done")])
        usage = SimpleNamespace(input_tokens=tokens, output_tokens=20, total_tokens=tokens + 20)
        return SimpleNamespace(output=[answer], usage=usage, status="completed", model="gpt-6.3-astra")

    monkeypatch.setattr(agent, "_interruptible_api_call", _provider)
    allow_finish = threading.Event()
    waited_for = PreparedCompaction._await

    def _release_then_wait(self, *args, **kwargs):
        allow_finish.set()
        return waited_for(self, *args, **kwargs)

    summaries: list[str] = []

    def _summarise(turns, focus_topic=None, **_):
        summaries.append(threading.current_thread().name)
        allow_finish.wait(timeout=10.0)
        return cc._with_summary_prefix(f"REAL-PREPARED-SUMMARY({len(turns)})")

    cc._generate_summary = _summarise
    try:
        res0 = _run_turn(agent, "turn 0 seed", base_msgs[1:])
        wait_until(lambda: summaries, what="background summary to start")
        # The next request repeats this one plus a new budget text of the same size.
        added = len(budget["instructions"]) // 4
        cc.context_length = sent[0].tokens + (3 * added if room == "for_the_turn_context" else added // 2)
        cc.threshold_tokens, cc.tail_token_budget = threshold, 600  # a new window derives its own
        with patch.object(PreparedCompaction, "_await", _release_then_wait):
            res1 = _run_turn(agent, "turn 1", res0["messages"])
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")

    assert not res1.get("compression_deferred"), "the turn ended because its own context did not fit"
    assert res1["completed"] and len(sent) == 2 and sent[1].tokens <= cc.context_length
    fits = room == "for_the_turn_context"
    assert (sent[1].budgets, sent[1].summary, sent[1].waited) == ((2, False, False) if fits else (1, True, True))
    assert summaries == ["compaction-prepare"], "the running pass was reused, not written again"


@pytest.fixture
def codex_wire():
    """A loopback Responses endpoint. ``bodies`` holds what arrived; usage bills ``extra`` tokens over the estimate."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from agent.chat_completion_helpers import estimate_request_context_tokens

    wire = SimpleNamespace(bodies=[], tokens=[], extra=0, before_reply=lambda: None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            wire.bodies.append(body)
            wire.tokens.append(estimate_request_context_tokens([body["input"], body["tools"]]) + wire.extra)
            number = len(wire.bodies)
            wire.before_reply()
            item = {"type": "message", "id": f"m{number}", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": f"done {number}", "annotations": []}]}
            usage = {"input_tokens": wire.tokens[-1], "output_tokens": 20, "total_tokens": wire.tokens[-1] + 20}
            reply = {"id": f"r{number}", "object": "response", "created_at": 1, "model": body["model"],
                     "status": "completed", "output": [item], "usage": usage}
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for event in ({"type": "response.output_item.done", "output_index": 0, "item": item},
                          {"type": "response.completed", "response": reply}):
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True).start()
    wire.url = f"http://127.0.0.1:{server.server_address[1]}/backend-api/codex"
    yield wire
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("room", ["for_the_request", "for_less"])
@pytest.mark.parametrize("case", ["measured", "retried", "rewritten", "new_catalog", "expired_catalog"])
def test_codex_persistent_updates_the_usage_reading_does_not_hold_are_counted(
    tmp_path, monkeypatch, codex_wire, case, room,
):
    """What the endpoint receives fits the window by its own count, and a turn never ends unsent: a turn with room
    for the updates dispatch adds skips the wait, one without takes the running summary."""
    from openai import OpenAI

    from agent import codex_persistent_turn as cpt, codex_service_tiers as tiers, model_metadata

    small, large = "Work until done. " * 40, "Work until done. " * 750
    text, budget_text = ("Persist. ", large) if case in ("measured", "retried") else (("Persist. " * 1500).strip(), small)
    added = max(len(text), len(budget_text)) // 4
    codex_wire.extra = 4 * added if case in ("measured", "retried") else 0
    base_url = "https://chatgpt.com/backend-api/codex"
    key = model_metadata._codex_oauth_token_fingerprint("test-key-1234567890", base_url)

    def publish(instructions):
        tiers.remember_catalog(key, [{"slug": "gpt-6.3-astra", "model_messages": {
            "persistent_instructions": instructions, "persistent_turn_budget": {
                "instructions": budget_text, "deadline_template": "Deadline: {{ deadline }}.",
                "budget_seconds": 86400, "refresh_interval_seconds": 43200}}}])

    monkeypatch.setattr(tiers, "_catalogs", {})
    publish(text)
    base_msgs = _messages(80)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(
        tmp_path, monkeypatch, context_length=400_000, threshold_tokens=threshold, provider="openai-codex",
        api_mode="codex_responses", model="gpt-6.3-astra", base_url=base_url,
        reasoning_config={"enabled": True, "effort": "persistent"},
    )
    agent._compression_feasibility_checked = True
    agent.codex_responses_native_compaction = False
    client = OpenAI(api_key="loopback", base_url=codex_wire.url, max_retries=0)
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **_kw: client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda *_a, **_kw: None)
    allow_finish = threading.Event()
    waited_for = PreparedCompaction._await

    def _release_then_wait(self, *args, **kwargs):
        allow_finish.set()
        return waited_for(self, *args, **kwargs)

    summaries: list[str] = []

    def _summarise(turns, focus_topic=None, **_):
        summaries.append(threading.current_thread().name)
        allow_finish.wait(timeout=20.0)
        return cc._with_summary_prefix(f"REAL-PREPARED-SUMMARY({len(turns)})")

    cc._generate_summary = _summarise
    projections: list[list[int]] = []
    project = cpt.project_codex_persistent_turn

    def updates_size(body):
        return sum(len(part["text"]) for item in body["input"] if item.get("role") == "developer"
                   for part in item["content"])

    def _project(*args, **kwargs):
        forms = project(*args, **kwargs)
        projections.append([updates_size(form.body) for form in forms])
        return forms

    monkeypatch.setattr(cpt, "project_codex_persistent_turn", _project)
    waited: list[bool] = []
    passes: list[int] = []
    codex_wire.before_reply = lambda: (waited.append(allow_finish.is_set()), passes.append(len(summaries)))
    try:
        history = _run_turn(agent, "turn 0", base_msgs[1:])["messages"]
        for _ in range(2 if case == "retried" else 1):  # /retry: the same turn over the shortened history
            answered = _run_turn(agent, "turn 1", history)["messages"]
        history = answered
        wait_until(lambda: summaries, what="background summary to start")
        assert len(codex_wire.bodies) == (3 if case == "retried" else 2)
        if case == "rewritten":  # the first turn's reply: its own updates stay valid, the second turn's do not
            history = [{"role": "assistant", "content": "edited"} if m.get("content") == "done 1" else m for m in history]
        elif case == "new_catalog":  # read by another chat of this process
            publish(text[:-8] + "Revised.")
        elif case == "expired_catalog":
            tiers._catalogs[key] = tiers._catalogs[key]._replace(fetched_at=0)
            monkeypatch.setattr(model_metadata, "_fetch_codex_oauth_context_lengths_with_source",
                                lambda *_a: publish(text[:-8] + "Revised."))
        roomy = added + added // 2 if case == "retried" else 2 * added  # the retried turn's text is in the reading
        cc.context_length = codex_wire.tokens[-1] + (roomy if room == "for_the_request" else added // 2)
        cc.threshold_tokens, cc.tail_token_budget = threshold, 600
        with patch.object(PreparedCompaction, "_await", _release_then_wait):
            result = _run_turn(agent, "turn 2", history)
    finally:
        allow_finish.set()
        wait_until(lambda: cc.prepared_compaction._pending is None, what="prepared worker cleanup")
        client.close()

    assert not result.get("compression_deferred"), "the turn ended because its own context did not fit"
    assert result["completed"] and codex_wire.tokens[-1] <= cc.context_length
    # an expired catalog may come back larger: nothing bounds it, so the turn takes the running summary
    fits = room == "for_the_request" and case != "expired_catalog"
    if fits:  # what was priced beforehand is what arrived
        assert updates_size(codex_wire.bodies[-1]) in projections[-1]
        assert ("'edited'" in str(codex_wire.bodies[-1]["input"])) is (case == "rewritten")
    assert waited[-1] is not fits
    assert ("REAL-PREPARED-SUMMARY" in str(codex_wire.bodies[-1]["input"])) is not fits
    assert passes[-1] == 1 and set(summaries) == {"compaction-prepare"}, "the running pass was reused"


@pytest.mark.parametrize("case", ["display", "sidecar", "replay", "tools", "override", "router", "anthropic", "codex"])
def test_deferral_prices_route_inputs_without_mutating_history(tmp_path, monkeypatch, case):
    from copy import deepcopy

    rows = _messages(24)
    agent, cc = _new_real_agent(tmp_path, monkeypatch, context_length=12000, threshold_tokens=5000)
    cc._session_id = agent.session_id = "projection"
    large = "content " * 10000
    if case in ("tools", "override"):
        huge = deepcopy(agent.tools)
        huge[0]["function"]["description"] = large
        agent.request_overrides = {"extra_body": {"tools": huge if case == "override" else agent.tools}}
        if case == "tools":
            agent.tools = huge
    elif case == "sidecar":
        rows[1].update(content=large, api_content="short")
    else:
        agent.api_mode = {"anthropic": "anthropic_messages", "codex": "codex_responses"}.get(case, agent.api_mode)
        rows[2].update({
            "router": {"reasoning_details": [{"type": "reasoning.text", "text": large}]},
            "replay": {"codex_reasoning_items": [{"type": "reasoning", "encrypted_content": large}]},
        }.get(case, {"display_metadata": {"diff": large}}))
    before = deepcopy(rows)
    note_output_reserve(agent, 1024)
    release = threading.Event()
    _, thread = _make_pending(cc, rows, agent.session_id, release=release)
    try:
        from agent.turn_api_request import deferred_request_fits
        from agent.turn_context import build_api_messages

        expected = case not in ("router", "override")
        assert defer_for_running_prepared(agent, rows, 5500) is expected
        assert rows == before
        agent._current_turn_timestamp = 0
        outgoing, _ = build_api_messages(agent, rows, current_turn_user_idx=None,
            ext_prefetch_cache=None, plugin_user_context=None, active_system_prompt=None)
        payload = agent._build_api_kwargs(outgoing)
        assert deferred_request_fits(agent, payload, 5500) is expected
    finally:
        release.set()
        thread.join(timeout=5)


def test_output_cap_is_reused_only_for_the_settings_it_was_sent_with(tmp_path, monkeypatch):
    """The cap comes from the last request on the route in use. After a model switch or a changed override,
    around a one-shot retry cap, or before any request, the next cap is unknown and compaction waits."""
    base_msgs = _messages(24)
    threshold = int(estimate_messages_tokens_rough(base_msgs) * 1.08)
    agent, cc = _new_real_agent(tmp_path, monkeypatch, context_length=threshold * 3, threshold_tokens=threshold)
    cc._session_id = agent.session_id = "sess-route"
    release = threading.Event()
    _pending, thread = _make_pending(cc, base_msgs, "sess-route", release=release)
    agent.client.chat.completions.create.side_effect = lambda **_kw: _loop_response(prompt_tokens=100)

    def _defers() -> bool:
        return defer_for_running_prepared(agent, base_msgs, threshold + 200)

    def _send_one_request() -> None:
        with patch.object(cc, "should_compress", return_value=False):
            assert _run_turn(agent, "hello", [])["completed"]
        cc._session_id = agent.session_id = "sess-route"

    try:
        assert not _defers(), "nothing sent yet: the cap is unknown"
        _send_one_request()
        assert _defers()

        first_model, agent.model = agent.model, "another/model"
        assert not _defers()
        agent.model = first_model
        assert _defers()

        agent.request_overrides["extra_body"] = {"max_tokens": 4096}
        assert not _defers(), "an override can raise the cap without a route change"
        _send_one_request()
        assert _defers()
        agent.request_overrides["extra_body"]["max_tokens"] = 8192
        assert not _defers()
        agent.request_overrides.clear()
        _send_one_request()
        assert _defers()

        agent._ephemeral_max_output_tokens = 4096
        assert not _defers(), "a truncated reply is retried with a larger cap"
        agent._ephemeral_max_output_tokens = None
        assert _defers()

        def _lower_the_cap(payload, **_kw):
            return SimpleNamespace(payload={**payload, "max_tokens": 16}, original_payload=payload, trace=[])

        agent.max_tokens = threshold * 2
        with patch("hermes_cli.middleware.apply_llm_request_middleware", side_effect=_lower_the_cap):
            _send_one_request()
        assert not _defers(), "a plugin lowered the cap for that request only"
        agent.max_tokens = 1024

        agent.model = "another/model"
        agent._ephemeral_max_output_tokens = 16
        _send_one_request()
        assert not _defers()
        _send_one_request()
        assert _defers()
    finally:
        release.set()
        thread.join(timeout=5.0)


@pytest.mark.parametrize("override", ["drops_the_updates", "keeps_the_updates"])
def test_projection_adds_only_the_persistent_updates_the_overridden_input_sends(tmp_path, monkeypatch, override):
    """An ``extra_body`` input override replaces the projected rows on the wire: updates it drops add nothing."""
    from agent import codex_persistent_turn as cpt
    from agent.turn_api_request import projected_request_fits

    rows = _messages(24)
    agent, _cc = _new_real_agent(tmp_path, monkeypatch, context_length=12000, threshold_tokens=5000)
    agent.api_mode = "codex_responses"
    update = cpt._developer("<developer_instructions>" + "Work until done. " * 2400 + "</developer_instructions>")

    def _project(body, _agent, **_kw):
        original = list(body["input"])
        with_update = [update, *original]
        wire = original if override == "drops_the_updates" else with_update
        return [cpt.ProjectedRequest({**body, "input": with_update, "extra_body": {"input": wire}}, [update])]

    monkeypatch.setattr(cpt, "request_reasoning", lambda _agent: ({"effort": "disabled"}, False))
    monkeypatch.setattr(cpt, "project_codex_persistent_turn", _project)
    assert projected_request_fits(agent, rows, None, 5500, 1024) is (override == "drops_the_updates")
