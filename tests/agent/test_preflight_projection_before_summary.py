"""Elective pre-API gate: the recoverable tool-result projection runs before the summary and skips it
only when the projected request re-measures under the threshold. A turn whose compaction guard is
paused and whose request fits the window is sent as-is, before any projection (#163542).

Real ``ContextCompressor`` bound to a real SQLite store under the test ``HERMES_HOME``; only the summary
pass (``agent._compress_context``) is a recording stand-in.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import turn_context as tc
from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor
from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from agent.compaction.turn.preflight_flow import PreflightGateVerdict, run_preflight_compression
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


def _transcript(ask: str) -> list[dict]:
    msgs: list[dict] = [{"role": "user", "content": "read them"}]
    for i in range(8):
        cid = "dup" if i in (2, 5) else f"call_{i}"
        msgs += [
            {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}]},
            {"role": "tool", "tool_call_id": cid, "content": f"BODY{i} " + "x" * 12_000},
        ]
    return msgs + [{"role": "assistant", "content": "delivered reply"}, {"role": "user", "content": ask}]


def _stored(db, sid):
    rows = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(include_row_ids=True))]
    for m in rows:
        m[_DB_PERSISTED_MARKER] = True
    return rows


def _pair(cid: str, body: str) -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": cid})}}]},
        {"role": "tool", "tool_call_id": cid, "content": body},
    ]


def _two_turns(new_bodies: int) -> tuple[list[dict], int]:
    """An older turn of seven read results (above the cold prune's reclaim gate), then the running turn's ``new_bodies`` fresh results
    (protected: the projection never shortens the running turn). Returns rows and the priced-prefix
    length (everything through the running turn's user row)."""
    rows: list[dict] = [{"role": "user", "content": "read them"}]
    for i in range(7):
        rows += _pair(f"o{i}", f"OLD{i} " + "x" * 12_000)
    rows += [{"role": "assistant", "content": "delivered"}, {"role": "user", "content": "now these"}]
    priced = len(rows)
    for i in range(new_bodies):
        rows += _pair(f"c{i}", f"NEW{i} " + "y" * 12_000)
    return rows, priced


def _pruned_files() -> list[Path]:
    pruned = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
    return sorted(pruned.iterdir()) if pruned.exists() else []


def _stubbed(rows: list[dict]) -> int:
    return sum(1 for m in rows if m.get("role") == "tool" and "full result:" in str(m.get("content")))


def _run_gate(
    ask: str,
    guard: TurnCompactionGuard | None = None,
    *,
    last_prompt_tokens: int = 0,
    prefill_messages: list[dict] | None = None,
    moa_prepared_request: dict | None = None,
    rows: list[dict] | None = None,
    anchor_prefix: int = 0,
    turn_start: int | None = None,
    foreign_lock: bool = False,
    provider: str = "openrouter",
    threshold: int = 20_000,
    cached_tokens: int = 0,
    window: int = 40_000,
):
    guard = guard or TurnCompactionGuard()
    home = Path(os.environ["HERMES_HOME"])
    db = open_persistence(profile_scope(home=home), eager=True)
    summaries: list[list[dict]] = []
    try:
        db.sessions.create(NewSession(session_id="s", source="cli"))
        db.messages.append_batch("s", [NewMessage.from_live(m) for m in (rows or _transcript(ask))])
        before = _stored(db, "s")
        if foreign_lock:
            assert db.coordination.try_acquire_compression_lock(session_id="s", holder="other", ttl_seconds=300)
        with patch("agent.compaction.context_compressor.get_model_context_length", return_value=40_000):
            comp = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1, protect_last_n=4)
        comp.bind_session_state(session_db=db, session_id="s", persistence=db)
        comp.context_length = window
        comp._threshold_tokens = threshold
        if last_prompt_tokens:
            comp.update_from_response({"prompt_tokens": last_prompt_tokens, "completion_tokens": 100, "total_tokens": last_prompt_tokens + 100})

        def _summary(messages, _system, **_kw):
            summaries.append(messages)
            return [messages[0], {"role": "user", "content": "[summary]"}, messages[-1]], "sys"

        agent = SimpleNamespace(
            context_compressor=comp, compression_enabled=True, model="test", provider=provider,
            base_url="https://openrouter.ai/api/v1", _compression_feasibility_checked=True, tools=None,
            _compression_feasibility_route=None, _last_compression_timed_out=None,
            _emit_status=lambda _m: None, _compress_context=_summary, session_id="s",
            iteration_budget=SimpleNamespace(refund=lambda: None), _interrupt_requested=False,
            compression_checkpoint_required=False, _emit_warning=lambda _m: None, max_tokens=4096,
            prefill_messages=prefill_messages or [], ephemeral_system_prompt=None, _session_db=db, persistence=db,
            _usage_anchor=None, _turn_base_usage_anchor=None, _turn_preflight_display_snapshot=None,
        )
        if anchor_prefix:
            from agent.compaction.context_accounting import capture_usage_anchor

            agent._usage_anchor = capture_usage_anchor(last_prompt_tokens, 0, before[:anchor_prefix])
        if cached_tokens:  # the last reply read its prompt from the provider's cache
            from agent.prompt_cache_clock import record_cache_response
            from agent.usage_pricing import CanonicalUsage

            record_cache_response(agent, CanonicalUsage(cache_read_tokens=cached_tokens), model="test", provider=provider,
                                  base_url=agent.base_url, api_mode="chat_completions")
        v = PreflightGateVerdict(
            action="fallthrough", pending_moa_prepared_request=None, messages=before, active_system_prompt="sys",
            conversation_history=None, api_call_count=1, compression_attempts=0, final_response=None, failed=False,
            _turn_exit_reason=None, _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
            _provider_overflow_recovery_pending=False, _last_preflight_pressure=None,
        )
        tokens = tc._preflight_request_tokens(agent, before, "sys")
        if last_prompt_tokens and not anchor_prefix:
            tokens = max(tokens, last_prompt_tokens)
        assert tokens >= comp.threshold_tokens
        guard_skips = guard.admits_skip(agent, tokens)
        v = run_preflight_compression(
            agent, v, compressor=comp, request_pressure_tokens=tokens, provider_overflow_preflight=False,
            defer_preflight=lambda _t: False, moa_prepared_request=moa_prepared_request, system_message="sys",
            user_message=ask, max_compression_attempts=3, effective_task_id="t",
            turn_start=len(before) - 1 if turn_start is None else turn_start, turn_compaction_guard=guard,
        )
        if foreign_lock:
            assert db.coordination.get_compression_lock_holder(session_id="s") == "other"
        return before, v, summaries, comp, agent, guard_skips
    finally:
        db.close()


def test_projection_that_fits_replaces_the_summary_and_is_recoverable():
    before, v, summaries, comp, agent, _skips = _run_gate("continue")

    assert v.action == "continue" and summaries == []
    assert v.compression_attempts == 0  # a projection is not a summary attempt
    assert not comp.should_compress(tc._preflight_request_tokens(agent, v.messages, "sys"))
    db = open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"])), eager=True)
    try:
        after = _stored(db, "s")
    finally:
        db.close()
    assert [(m.get("role"), m.get("tool_call_id")) for m in after] == [(m.get("role"), m.get("tool_call_id")) for m in before]
    stubs = [m for m in after if m.get("role") == "tool" and "full result:" in str(m.get("content"))]
    assert stubs
    originals = {m["content"] for m in before if m.get("role") == "tool"}
    for stub in stubs:
        path = Path(os.path.expanduser(stub["content"].rsplit("full result: ", 1)[1].strip().split()[0]))
        assert path.read_text() in originals
    assert after[-1]["content"] == "continue"


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("failure", ["no_fit", "archive_write_failed"])
def test_projection_that_cannot_fit_or_archive_leaves_the_summary_untouched_originals(failure, paused):
    ask = "review: " + "y" * 90_000 if failure == "no_fit" else "continue"
    ctx = patch("tools.results._write_to_spillover", return_value=None) if failure != "no_fit" else contextlib.nullcontext()
    guard = TurnCompactionGuard()
    guard.paused = paused
    with ctx:
        before, v, summaries, _comp, _agent, skips = _run_gate(ask, guard)
    if skips:  # a paused guard that admits sending as-is wins before projection and summary
        assert v.action == "fallthrough" and summaries == []
        return

    assert v.action == "continue" and len(summaries) == 1
    # The summarizer read every original body: nothing was stubbed before it.
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    pruned = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
    assert not pruned.exists() or not any(pruned.iterdir())


def test_paused_turn_that_fits_the_window_sends_as_is_before_any_projection():
    guard = TurnCompactionGuard()
    guard.paused = True
    before, v, summaries, _comp, _agent, skips = _run_gate("continue", guard)

    assert skips, "precondition: the paused guard must admit this request (it fits the 40K window)"
    assert v.action == "fallthrough" and summaries == [] and v.messages is before
    assert guard.strikes == 0
    pruned = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
    assert not pruned.exists() or not any(pruned.iterdir())
    db = open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"])), eager=True)
    try:
        assert [m.get("content") for m in _stored(db, "s")] == [m.get("content") for m in before]
    finally:
        db.close()


def test_projection_rejected_when_last_real_prompt_tokens_above_threshold():
    before, v, summaries, _comp, _agent, _skips = _run_gate("continue", last_prompt_tokens=22_000)

    assert v.action == "continue" and len(summaries) == 1
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    pruned = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
    assert not pruned.exists() or not any(pruned.iterdir())


def test_projection_rejected_when_request_only_prefill_exceeds_threshold():
    prefill = [{"role": "user", "content": "P" * 90_000}]
    before, v, summaries, _comp, _agent, _skips = _run_gate("continue", prefill_messages=prefill)

    assert v.action == "continue" and len(summaries) == 1
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    pruned = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
    assert not pruned.exists() or not any(pruned.iterdir())


def test_projection_preserves_moa_prepared_request_on_continue():
    moa_req = {"messages": [{"role": "user", "content": "moa"}]}
    _before, v, summaries, _comp, _agent, _skips = _run_gate("continue", moa_prepared_request=moa_req)

    assert v.action == "continue" and summaries == []
    assert v.pending_moa_prepared_request is moa_req


def test_projection_skips_kwargs_only_plugin_engine():
    from agent.compaction.turn.preflight_flow import _proactive_tool_result_prune

    called = []

    class _KwargsEngine:
        def prune_tool_results_only(self, messages, current_tokens=None, **kw):
            called.append(kw)
            return list(messages), 1

    msgs = [{"role": "user", "content": "hi"}]
    agent = SimpleNamespace(compression_checkpoint_required=False)
    out = _proactive_tool_result_prune(agent, _KwargsEngine(), msgs, 0, accept=lambda _m: True)
    assert out is msgs and called == []


def test_projection_counts_the_provider_gap_of_an_anchored_request():
    """Dense/non-ASCII content: the provider counts more than the rough estimator. The anchored gate
    figure carries that gap; rewriting old rows retires the anchor, so the fit check must keep the gap
    rather than re-measure rough-only. Last real reading is under the threshold, so the floor alone
    cannot reject."""
    rows, priced = _two_turns(new_bodies=8)
    rough_prefix = tc.estimate_request_tokens_rough(rows[:priced], system_prompt="sys")
    provider_prefix = rough_prefix + 8_000  # what the provider reported for the priced prefix
    assert provider_prefix < 30_000
    before, v, summaries, _comp, _agent, _skips = _run_gate(
        "now these", rows=rows, anchor_prefix=priced, last_prompt_tokens=provider_prefix, turn_start=priced - 1,
        threshold=30_000)

    assert v.action == "continue" and len(summaries) == 1, "the projected request would still be over threshold"
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    assert _pruned_files() == []


def test_projection_commits_under_an_anchored_gap_that_still_fits():
    """Positive control for the gap case: same anchored shape, fewer fresh results; the projected
    request plus the whole provider gap fits, so the projection replaces the summary."""
    rows, priced = _two_turns(new_bodies=3)
    rough_prefix = tc.estimate_request_tokens_rough(rows[:priced], system_prompt="sys")
    _before, v, summaries, _comp, _agent, _skips = _run_gate(
        "now these", rows=rows, anchor_prefix=priced, last_prompt_tokens=rough_prefix + 8_000,
        turn_start=priced - 1, threshold=30_000)

    assert v.action == "continue" and summaries == []
    assert _stubbed(v.messages) == 7 and len(_pruned_files()) == 7


def _gap(anchor: dict | None, rows: list[dict]) -> int:
    """Provider-vs-rough excess an anchored reading of ``rows`` carries."""
    from agent.compaction.context_accounting import anchored_context_tokens
    from agent.model_metadata import estimate_messages_tokens_rough

    reading = anchored_context_tokens(rows, anchor)
    assert reading is not None, "the usage anchor must still price these rows"
    return reading - estimate_messages_tokens_rough(rows)


def _first_reading_gap(before: list[dict], prompt_tokens: int, priced: int) -> int:
    from agent.compaction.context_accounting import capture_usage_anchor

    return _gap(capture_usage_anchor(prompt_tokens, 0, before[:priced]), before)


def test_anchored_projection_commits_when_the_last_real_reading_is_above_threshold():
    """The last real reading priced the old bodies, so it sits above the threshold; projecting them away
    fits by the provider's own count. The fit must not floor the projected request at that stale reading
    (joint NoWastedSummary), and the next request assembly must agree: the anchor is re-priced for the
    rewritten rows, keeping the whole provider gap, so the re-entered gate neither summarizes nor floors."""
    rows, priced = _two_turns(new_bodies=3)
    rough_prefix = tc.estimate_request_tokens_rough(rows[:priced], system_prompt="sys")
    provider_prefix = rough_prefix + 8_000
    threshold = provider_prefix - 1_000
    before, v, summaries, comp, agent, _skips = _run_gate(
        "now these", rows=rows, anchor_prefix=priced, last_prompt_tokens=provider_prefix,
        turn_start=priced - 1, threshold=threshold)

    assert v.action == "continue" and summaries == []
    assert _stubbed(v.messages) == 7 and len(_pruned_files()) == 7
    # The over-threshold real reading priced the stubbed bodies: re-priced with the anchor (no stale floor).
    assert comp.last_real_prompt_tokens < comp.threshold_tokens < provider_prefix
    reentry = tc._preflight_request_tokens(agent, v.messages, "sys")
    assert agent._request_pressure_anchored is True
    assert not comp.should_compress(reentry)
    assert _gap(agent._usage_anchor, v.messages) == _first_reading_gap(before, provider_prefix, priced)  # whole gap kept


def test_anchor_reprice_credits_only_rows_the_reading_priced():
    """The last reading priced only the first four old results; the other three were appended after it
    and are measured rough by the anchor's delta walk. Stubbing all seven may credit only the four priced
    bodies to the provider count: crediting the unpriced stubs too would forget real context."""
    rows, _priced = _two_turns(new_bodies=3)
    partial = 1 + 2 * 4
    turn_user = next(i for i, m in enumerate(rows) if m.get("content") == "now these")
    rough_partial = tc.estimate_request_tokens_rough(rows[:partial], system_prompt="sys")
    before, v, summaries, _comp, agent, _skips = _run_gate(
        "now these", rows=rows, anchor_prefix=partial, last_prompt_tokens=rough_partial + 6_000,
        turn_start=turn_user, threshold=30_000)

    assert v.action == "continue" and summaries == []
    assert _stubbed(v.messages[partial:]) == 3, "precondition: the unpriced old results were stubbed"
    assert _gap(agent._usage_anchor, v.messages) == _first_reading_gap(before, rough_partial + 6_000, partial)


def test_anchored_projection_still_counts_request_only_context_the_reading_lacks():
    """The re-priced anchor covers the transcript the provider priced; request-only context it never saw
    (here a large prefill) must still keep the projected request over the threshold."""
    rows, priced = _two_turns(new_bodies=3)
    rough_prefix = tc.estimate_request_tokens_rough(rows[:priced], system_prompt="sys")
    before, v, summaries, _comp, _agent, _skips = _run_gate(
        "now these", rows=rows, anchor_prefix=priced, last_prompt_tokens=rough_prefix, turn_start=priced - 1,
        threshold=25_000, prefill_messages=[{"role": "user", "content": "P" * 70_000}])

    assert v.action == "continue" and len(summaries) == 1
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    assert _pruned_files() == []


def test_projection_skips_while_another_holder_has_the_compression_lock():
    """A projection is a durable history rewrite: it commits only under the session compression lock.
    With another holder in place it changes nothing (the summary path's own lock-skip applies)."""
    before, _v, summaries, _comp, _agent, _skips = _run_gate("continue", foreign_lock=True)

    db = open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"])), eager=True)
    try:
        assert [m.get("content") for m in _stored(db, "s")] == [m.get("content") for m in before]
    finally:
        db.close()
    assert _pruned_files() == []
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]


@pytest.mark.parametrize("cold", [False, True])
def test_projection_accounts_the_prune_by_the_real_cache_state(cold):
    """The projection enters on the cold gate (the summary would rewrite the prefix anyway), but a
    warm-cache commit must move the warm runway and bank no cold credit."""
    with patch("agent.prompt_cache_clock.prompt_cache_is_cold", return_value=cold):
        _before, v, summaries, comp, _agent, _skips = _run_gate("continue")

    assert v.action == "continue" and summaries == [] and _stubbed(v.messages)
    if cold:
        assert comp._proactive_prune_cold_credit > 0 and comp._proactive_prune_rearm_tokens == 0
    else:
        assert comp._proactive_prune_cold_credit == 0 and comp._proactive_prune_rearm_tokens > 0


@pytest.mark.parametrize("cached_tokens, room, summarized", [(20_000, 0.05, True), (20_000, 0.30, False), (0, 0.05, False)],
                         ids=["cached, little room", "cached, real room", "no cache, little room"])
def test_a_prune_that_breaks_a_warm_cache_must_buy_real_room(cached_tokens, room, summarized):
    """A prune that lands just under the threshold makes the provider read the whole prompt again, and the summary
    still follows a few calls later: two cache breaks for one (#181140). Without a cached prefix, or with real
    room, the prune still replaces the summary."""
    _before, v, _summaries, _comp, agent, _skips = _run_gate("continue")
    projected = tc._preflight_request_tokens(agent, v.messages, "sys")
    for name in _pruned_files():
        name.unlink()
    Path(os.environ["HERMES_HOME"], "state.db").rename(Path(os.environ["HERMES_HOME"], "sizing.db"))

    before, v, summaries, _comp, _agent, _skips = _run_gate(
        "continue", threshold=int(projected / (1 - room)), cached_tokens=cached_tokens)

    assert len(summaries) == int(summarized) and bool(_stubbed(v.messages)) is not summarized
    if summarized:
        assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before] and _pruned_files() == []


def _tight_warm_gate(**options):
    """The gate for a warm chat whose prune would land 5% under the threshold."""
    _before, v, _summaries, _comp, agent, _skips = _run_gate("continue")
    projected = tc._preflight_request_tokens(agent, v.messages, "sys")
    for name in _pruned_files():
        name.unlink()
    Path(os.environ["HERMES_HOME"], "state.db").rename(Path(os.environ["HERMES_HOME"], "sizing.db"))
    return _run_gate("continue", threshold=int(projected / 0.95), cached_tokens=20_000, **options)


def test_a_chat_over_the_models_window_keeps_the_prune_that_fits():
    """It cannot be sent as it is, so refusing the prune leaves only the summary, and its timeout ends the turn."""
    _before, v, summaries, _comp, _agent, _skips = _tight_warm_gate(window=8_000)
    assert summaries == [] and _stubbed(v.messages)


def test_room_is_not_measured_with_the_results_being_removed():
    """Without a usage anchor the last real reading floors the fit; it still counts the removed results, so as a
    measure of room it would refuse a prune that frees most of the chat."""
    _before, v, summaries, _comp, _agent, _skips = _run_gate(
        "continue", threshold=20_000, last_prompt_tokens=19_000, cached_tokens=16_000)
    assert summaries == [] and _stubbed(v.messages)


def _run_post_tool(*, provider: str = "openrouter", plugin_user_context: str = ""):
    from agent.compaction.turn.preflight_flow import compress_after_tool_results

    home = Path(os.environ["HERMES_HOME"])
    db = open_persistence(profile_scope(home=home), eager=True)
    summaries: list[list[dict]] = []
    try:
        db.sessions.create(NewSession(session_id="s", source="cli"))
        db.messages.append_batch("s", [NewMessage.from_live(m) for m in _transcript("continue")])
        before = _stored(db, "s")
        with patch("agent.compaction.context_compressor.get_model_context_length", return_value=40_000):
            comp = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1, protect_last_n=4)
        comp.bind_session_state(session_db=db, session_id="s", persistence=db)
        comp._threshold_tokens = 20_000

        def _summary(messages, _system, **_kw):
            summaries.append(messages)
            return [messages[0], {"role": "user", "content": "[summary]"}, messages[-1]], "sys"

        agent = SimpleNamespace(
            context_compressor=comp, compression_enabled=True, model="test", provider=provider,
            base_url="https://openrouter.ai/api/v1", _compression_feasibility_checked=True, tools=None,
            _compression_feasibility_route=None, _last_compression_timed_out=None,
            _emit_status=lambda _m: None, _compress_context=_summary, session_id="s",
            _interrupt_requested=False, compression_checkpoint_required=False, _emit_warning=lambda _m: None,
            max_tokens=4096, prefill_messages=[], ephemeral_system_prompt=None, _session_db=db, persistence=db,
            _safe_print=lambda *_a: None,
            _warn_context_overflow_blocked=lambda *_a, **_k: None, api_mode="chat_completions",
            _current_turn_message_uid=None, _usage_anchor=None, _turn_base_usage_anchor=None,
            _turn_preflight_display_snapshot=None,
        )
        extra = {"plugin_user_context": plugin_user_context} if plugin_user_context else {}
        out = compress_after_tool_results(
            agent, messages=before, system_message="sys", user_message="continue", active_system_prompt="sys",
            conversation_history=None, compression_attempts=0, max_compression_attempts=3, effective_task_id="t",
            final_response=None, turn_exit_reason=None, current_turn_user_idx=len(before) - 1,
            turn_compaction_guard=TurnCompactionGuard(), **extra,
        )
        return before, out, summaries
    finally:
        db.close()


def test_post_tool_moa_without_aggregator_usage_summarizes_originals():
    before, _out, summaries = _run_post_tool(provider="moa")

    assert len(summaries) == 1
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    assert _pruned_files() == []


def test_post_tool_counts_request_only_turn_context_without_usage():
    """The provider omitted usage, so post-tool pressure is the rough transcript. The turn's plugin /
    memory context reaches the next request only: the fit check must count it."""
    before, _out, summaries = _run_post_tool(plugin_user_context="C" * 80_000)

    assert len(summaries) == 1
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    assert _pruned_files() == []


def test_post_tool_projection_without_usage_still_replaces_the_summary():
    _before, out, summaries = _run_post_tool()

    assert summaries == [] and _stubbed(out.messages)
