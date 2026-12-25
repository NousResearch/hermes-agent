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
from agent.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor
from agent.turn_compaction_guard import TurnCompactionGuard
from agent.turn_preflight import PreflightGateVerdict, run_preflight_compression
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


def _run_gate(
    ask: str,
    guard: TurnCompactionGuard | None = None,
    *,
    last_prompt_tokens: int = 0,
    prefill_messages: list[dict] | None = None,
    moa_prepared_request: dict | None = None,
):
    guard = guard or TurnCompactionGuard()
    home = Path(os.environ["HERMES_HOME"])
    db = open_persistence(profile_scope(home=home), eager=True)
    summaries: list[list[dict]] = []
    try:
        db.sessions.create(NewSession(session_id="s", source="cli"))
        db.messages.append_batch("s", [NewMessage.from_live(m) for m in _transcript(ask)])
        before = _stored(db, "s")
        with patch("agent.context_compressor.get_model_context_length", return_value=40_000):
            comp = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1, protect_last_n=4)
        comp.bind_session_state(session_db=db, session_id="s", persistence=db)
        comp._threshold_tokens = 20_000
        if last_prompt_tokens:
            comp.update_from_response({"prompt_tokens": last_prompt_tokens, "completion_tokens": 100, "total_tokens": last_prompt_tokens + 100})

        def _summary(messages, _system, **_kw):
            summaries.append(messages)
            return [messages[0], {"role": "user", "content": "[summary]"}, messages[-1]], "sys"

        agent = SimpleNamespace(
            context_compressor=comp, compression_enabled=True, model="test", provider="openrouter",
            base_url="https://openrouter.ai/api/v1", _compression_feasibility_checked=True, tools=None,
            _emit_status=lambda _m: None, _compress_context=_summary, session_id="s",
            iteration_budget=SimpleNamespace(refund=lambda: None), _interrupt_requested=False,
            compression_checkpoint_required=False, _emit_warning=lambda _m: None, max_tokens=4096,
            prefill_messages=prefill_messages or [],
        )
        v = PreflightGateVerdict(
            action="fallthrough", pending_moa_prepared_request=None, messages=before, active_system_prompt="sys",
            conversation_history=None, api_call_count=1, compression_attempts=0, final_response=None, failed=False,
            _turn_exit_reason=None, _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
            _provider_overflow_recovery_pending=False, _last_preflight_pressure=None,
        )
        tokens = tc._preflight_request_tokens(agent, before, "sys")
        if last_prompt_tokens:
            tokens = max(tokens, last_prompt_tokens)
        assert tokens >= comp.threshold_tokens
        guard_skips = guard.admits_skip(agent, tokens)
        v = run_preflight_compression(
            agent, v, compressor=comp, request_pressure_tokens=tokens, provider_overflow_preflight=False,
            defer_preflight=lambda _t: False, moa_prepared_request=moa_prepared_request, system_message="sys",
            user_message=ask, max_compression_attempts=3, effective_task_id="t", turn_start=len(before) - 1,
            turn_compaction_guard=guard,
        )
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
    from agent.turn_preflight import _proactive_tool_result_prune

    called = []

    class _KwargsEngine:
        def prune_tool_results_only(self, messages, current_tokens=None, **kw):
            called.append(kw)
            return list(messages), 1

    msgs = [{"role": "user", "content": "hi"}]
    agent = SimpleNamespace(compression_checkpoint_required=False)
    out = _proactive_tool_result_prune(agent, _KwargsEngine(), msgs, 0, accept=lambda _m: True)
    assert out is msgs and called == []
