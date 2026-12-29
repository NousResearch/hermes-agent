"""Turn-start threshold compaction runs the recoverable tool-result projection before the summary
(Greptile 5054128053 on #176287): a conversation that starts a turn over the threshold skips the
summary when projecting older tool results alone fits everything known at turn start.

Driven through ``run_turn_start_compaction`` (turn setup) with a real ``ContextCompressor`` bound to a
real SQLite store under the test ``HERMES_HOME``; only the summary pass (``agent._compress_context``) is
a recording stand-in.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import turn_context as tc
from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor
from agent.compaction.turn.preflight_flow import run_turn_start_compaction
from agent.compaction.context_accounting import capture_usage_anchor
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

THRESHOLD = 30_000


def _rows(ask: str) -> list[dict]:
    """Seven older read results (well above the prune's reclaim gate), a delivered reply, then this
    turn's user row."""
    rows: list[dict] = [{"role": "user", "content": "read them"}]
    for i in range(7):
        cid = f"o{i}"
        rows += [
            {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": cid})}}]},
            {"role": "tool", "tool_call_id": cid, "content": f"OLD{i} " + "x" * 12_000},
        ]
    return rows + [{"role": "assistant", "content": "delivered"}, {"role": "user", "content": ask}]


def _stored(db) -> list[dict]:
    rows = [m.as_openai_message() for m in db.messages.read_conversation("s", ConversationRequest(include_row_ids=True))]
    for m in rows:
        m[_DB_PERSISTED_MARKER] = True
    return rows


def _pruned_files() -> list[Path]:
    pruned = Path(os.environ["HERMES_HOME"]) / "cache" / "pruned"
    return sorted(pruned.iterdir()) if pruned.exists() else []


def _stubbed(rows: list[dict]) -> int:
    return sum(1 for m in rows if m.get("role") == "tool" and "full result:" in str(m.get("content")))


def _turn_start(ask: str, *, gap: int = 0, provider: str = "openrouter", memory_manager=None, **extra):
    """Resumed session: the previous request (everything before this turn's user row) was answered with
    real usage (``gap`` tokens above the rough estimate) under the threshold; this turn's ask pushes the
    anchored turn-start reading over it."""
    db = open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"])), eager=True)
    summaries: list[list[dict]] = []
    try:
        db.sessions.create(NewSession(session_id="s", source="cli"))
        db.messages.append_batch("s", [NewMessage.from_live(m) for m in _rows(ask)])
        before = _stored(db)
        idx = len(before) - 1
        with patch("agent.compaction.context_compressor.get_model_context_length", return_value=40_000):
            comp = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1, protect_last_n=4)
        comp.bind_session_state(session_db=db, session_id="s", persistence=db)
        comp._threshold_tokens = THRESHOLD
        provider_prefix = tc.estimate_request_tokens_rough(before[:idx], system_prompt="sys") + gap
        assert provider_prefix < THRESHOLD
        comp.update_from_response(
            {"prompt_tokens": provider_prefix, "completion_tokens": 100, "total_tokens": provider_prefix + 100})

        def _summary(messages, _system, **_kw):
            summaries.append(messages)
            return [messages[0], {"role": "user", "content": "[summary]"}, messages[-1]], "sys"

        agent = SimpleNamespace(
            context_compressor=comp, compression_enabled=True, model="test", provider=provider,
            base_url="https://openrouter.ai/api/v1", api_mode="chat_completions", tools=None,
            _compression_feasibility_checked=True, _emit_status=lambda _m: None, _compress_context=_summary,
            _compression_feasibility_route=None, _last_compression_timed_out=None,
            session_id="s", _interrupt_requested=False, compression_checkpoint_required=False,
            _emit_warning=lambda _m: None, _warn_context_overflow_blocked=lambda *_a, **_k: None,
            max_tokens=4096, prefill_messages=[], ephemeral_system_prompt=None, _session_db=db, persistence=db,
            compression_idle_compact_after_seconds=0, max_compression_attempts=3, _current_turn_message_uid=None,
            _memory_manager=memory_manager,
            _usage_anchor=capture_usage_anchor(provider_prefix, 0, before[:idx]),
            _turn_base_usage_anchor=None, _turn_preflight_display_snapshot=None,
        )
        assert comp.should_compress(tc._preflight_request_tokens(agent, before, "sys")), "precondition: over threshold"
        out = run_turn_start_compaction(
            agent, messages=before, system_message="sys", active_system_prompt="sys", conversation_history=None,
            current_turn_user_idx=idx, user_message=ask, effective_task_id="t", **extra,
        )
        return before, out, summaries, agent
    finally:
        db.close()


ASK = "now this: " + "q" * 36_000  # ~9K tokens: the anchored reading crosses the threshold


def test_turn_start_over_threshold_projects_instead_of_summarizing():
    before, out, summaries, agent = _turn_start(ASK)

    assert summaries == [], "the projection alone fits: no summary at turn start"
    assert not out.compressed and not out.blocked
    assert _stubbed(out.messages) == len(_pruned_files()) == 6  # the newest result sits in the protected tail
    idx = len(before) - 1
    assert out.current_turn_user_idx == idx and out.messages[idx]["content"] == ASK  # running turn intact
    assert not agent.context_compressor.should_compress(
        tc._preflight_request_tokens(agent, out.messages, "sys", anchored=False))
    db = open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"])), eager=True)
    try:
        after = _stored(db)
        assert db.coordination.get_compression_lock_holder(session_id="s") is None
    finally:
        db.close()
    assert [(m.get("role"), m.get("tool_call_id")) for m in after] == [
        (m.get("role"), m.get("tool_call_id")) for m in before]
    originals = {m["content"] for m in before if m.get("role") == "tool"}
    for stub in (m for m in after if m.get("role") == "tool" and "full result:" in str(m.get("content"))):
        path = Path(os.path.expanduser(stub["content"].rsplit("full result: ", 1)[1].strip().split()[0]))
        assert path.read_text() in originals


def _assert_summary_on_originals(before, out, summaries):
    assert len(summaries) == 1 and out.compressed
    assert [m.get("content") for m in summaries[0]] == [m.get("content") for m in before]
    assert _pruned_files() == []


def test_turn_start_projection_that_cannot_fit_summarizes_untouched_originals():
    before, out, summaries, _agent = _turn_start("big: " + "q" * 110_000)

    _assert_summary_on_originals(before, out, summaries)


def test_turn_start_projection_counts_plugin_context_on_top_of_the_anchored_gap():
    """The anchored turn-start reading carries the provider gap but not this turn's plugin context
    (stamped after compaction). Each alone fits after projection; together they do not."""
    gap, context = 8_000, "C" * 52_000  # ~13K tokens of pre_llm_call context; projected rows ~10K
    before, out, summaries, _agent = _turn_start(ASK, gap=gap, plugin_user_context=context)

    _assert_summary_on_originals(before, out, summaries)


def test_turn_start_projection_with_gap_alone_still_projects():
    _before, out, summaries, _agent = _turn_start(ASK, gap=8_000)

    assert summaries == [] and _stubbed(out.messages) == 6


def test_turn_start_projection_with_plugin_context_alone_still_projects():
    _before, out, summaries, _agent = _turn_start(ASK, plugin_user_context="C" * 52_000)

    assert summaries == [] and _stubbed(out.messages) == 6


def test_turn_start_skips_projection_when_memory_prefetch_is_still_unknown():
    """External memory prefetch lands after turn-start compaction and its size is unknown: summarize as
    before rather than commit stubs the next request may have to summarize."""
    before, out, summaries, _agent = _turn_start(ASK, memory_manager=object())

    _assert_summary_on_originals(before, out, summaries)


def test_turn_start_moa_route_summarizes_untouched_originals():
    before, out, summaries, _agent = _turn_start(ASK, provider="moa")

    _assert_summary_on_originals(before, out, summaries)


def test_turn_start_projection_waits_for_the_saved_input():
    """Input not known to be saved: the whole turn-start compaction is skipped, projection included."""
    with patch.object(tc, "save_input_before_compaction", return_value=False):
        before, out, summaries, _agent = _turn_start(ASK)

    assert summaries == [] and _pruned_files() == [] and out.messages is before and not out.compressed
