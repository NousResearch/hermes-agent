"""A committed tool-result projection leaves one context-size authority (Bear P2 5055745109 on #176287).

No recorded size may still describe the pre-projection transcript: a speculative display seed is rolled
back, real readings are credited by the same provider count the usage anchor loses (gap kept), the
turn-base anchor is re-priced (the same object when it was the same anchor), and the interrupted-turn
snapshot follows. Driven through the real turn-start, pre-API and post-tool entry points with a real
``ContextCompressor`` on a real SQLite store under the test ``HERMES_HOME``; only the summary pass
(``agent._compress_context``) is a recording stand-in.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import turn_context as tc
from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, ContextCompressor
from agent.conversation_loop import _pressure_with_real_floor
from agent.interrupt_control import _STEER_STAGE_KEY
from agent.model_metadata import estimate_messages_tokens_rough
from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from agent.compaction.turn.preflight_flow import run_turn_start_compaction
from agent.turn_finalizer import _rollback_interrupted_preflight_display
from agent.compaction.turn.preflight_flow import PreflightGateVerdict, compress_after_tool_results, run_preflight_compression
from agent.compaction.context_accounting import anchored_context_tokens, capture_usage_anchor, set_usage_anchor
from gateway.session_usage import _context as gateway_context
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

THRESHOLD = 30_000
ASK = "now this: " + "q" * 36_000  # ~9K tokens: crosses the threshold on top of seven old results


def _pair(cid: str, body: str) -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": cid})}}]},
        {"role": "tool", "tool_call_id": cid, "content": body},
    ]


def _rows(ask: str) -> list[dict]:
    rows: list[dict] = [{"role": "user", "content": "read them"}]
    for i in range(7):
        rows += _pair(f"o{i}", f"OLD{i} " + "x" * 12_000)
    return rows + [{"role": "assistant", "content": "delivered"}, {"role": "user", "content": ask}]


def _stored(db) -> list[dict]:
    rows = [m.as_openai_message() for m in db.messages.read_conversation("s", ConversationRequest(include_row_ids=True))]
    for m in rows:
        m[_DB_PERSISTED_MARKER] = True
    return rows


def _stubbed(rows: list[dict]) -> int:
    return sum(1 for m in rows if m.get("role") == "tool" and "full result:" in str(m.get("content")))


@contextlib.contextmanager
def _session(rows: list[dict], *, threshold: int = THRESHOLD):
    db = open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"])), eager=True)
    try:
        db.sessions.create(NewSession(session_id="s", source="cli"))
        db.messages.append_batch("s", [NewMessage.from_live(m) for m in rows])
        with patch("agent.compaction.context_compressor.get_model_context_length", return_value=40_000):
            comp = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1, protect_last_n=4)
        comp.bind_session_state(session_db=db, session_id="s", persistence=db)
        comp._threshold_tokens = threshold
        summaries: list[list[dict]] = []

        def _summary(messages, _system, **_kw):
            summaries.append(list(messages))
            return [messages[0], {"role": "user", "content": "[summary]"}, messages[-1]], "sys"

        agent = SimpleNamespace(
            context_compressor=comp, compression_enabled=True, model="test", provider="openrouter",
            base_url="https://openrouter.ai/api/v1", api_mode="chat_completions", tools=None,
            _compression_feasibility_checked=True, _emit_status=lambda _m: None, _compress_context=_summary,
            _compression_feasibility_route=None, _last_compression_timed_out=None,
            session_id="s", _interrupt_requested=False, compression_checkpoint_required=False,
            _emit_warning=lambda _m: None, _warn_context_overflow_blocked=lambda *_a, **_k: None,
            _safe_print=lambda *_a: None, max_tokens=4096, prefill_messages=[], ephemeral_system_prompt=None,
            _session_db=db, persistence=db, compression_idle_compact_after_seconds=0, max_compression_attempts=3,
            _current_turn_message_uid=None, _memory_manager=None, _usage_anchor=None, _turn_base_usage_anchor=None,
            _turn_preflight_display_snapshot=None,
            iteration_budget=SimpleNamespace(refund=lambda: None),
        )
        yield db, comp, agent, summaries
    finally:
        db.close()


def _real_reading(comp, agent, rows: list[dict], prompt_tokens: int, *, turn_base: str = "same") -> dict:
    """The provider answered the request ``rows`` with ``prompt_tokens``: real reading plus usage anchor."""
    comp.update_from_response({"prompt_tokens": prompt_tokens, "completion_tokens": 0, "total_tokens": prompt_tokens})
    anchor = capture_usage_anchor(prompt_tokens, 0, rows)
    set_usage_anchor(agent, anchor, turn_base=turn_base == "same")
    if turn_base == "distinct":  # the turn's first response priced an earlier prefix
        earlier = rows[:-2]
        agent._turn_base_usage_anchor = capture_usage_anchor(prompt_tokens - 1_000, 0, earlier)
    return anchor


def _turn_start(agent, messages: list[dict], ask: str):
    return run_turn_start_compaction(
        agent, messages=messages, system_message="sys", active_system_prompt="sys", conversation_history=None,
        current_turn_user_idx=len(messages) - 1, user_message=ask, effective_task_id="t")


def _post_tool(agent, messages: list[dict], turn_user: int):
    return compress_after_tool_results(
        agent, messages=messages, system_message="sys", user_message="u", active_system_prompt="sys",
        conversation_history=None, compression_attempts=0, max_compression_attempts=3, effective_task_id="t",
        final_response=None, turn_exit_reason=None, current_turn_user_idx=turn_user,
        turn_compaction_guard=TurnCompactionGuard())


def _tool_round(db, messages: list[dict], cid: str) -> list[dict]:
    new = _pair(cid, "small result " + cid)
    db.messages.append_batch("s", [NewMessage.from_live(m) for m in new])
    return [*messages, *new]


def _next_turn(db, messages: list[dict], n: int) -> list[dict]:
    new = [{"role": "assistant", "content": f"reply {n}"}, {"role": "user", "content": f"next {n}"}]
    db.messages.append_batch("s", [NewMessage.from_live(m) for m in new])
    return _stored(db)


def test_usage_less_seed_is_rolled_back_so_the_tool_round_and_next_two_turns_never_summarize():
    """Provider omits usage: turn start seeds ``last_prompt_tokens`` with the over-threshold estimate, then the
    projection shrinks the request. The seed must not survive to be read as real usage after the tool round."""
    with _session(_rows(ASK)) as (db, comp, agent, summaries):
        comp.note_usage_less_response()  # an earlier response carried no usage: estimates decide
        before = _stored(db)
        out = _turn_start(agent, before, ASK)
        assert summaries == [] and _stubbed(out.messages) == 6, "precondition: turn start projected"

        messages = _tool_round(db, out.messages, "t0")
        v = _post_tool(agent, messages, len(before) - 1)
        assert summaries == [] and not v.end_turn, "the projected request is under the threshold"
        assert comp.last_prompt_tokens == 0 and agent._turn_preflight_display_snapshot == 0
        _rollback_interrupted_preflight_display(agent, True)  # Stop before any response
        assert comp.last_prompt_tokens == 0

        for n in (1, 2):  # the next two turns re-seed from the projected transcript
            messages = _next_turn(db, v.messages, n)
            out = _turn_start(agent, messages, f"next {n}")
            seed = comp.last_prompt_tokens
            assert 0 < seed < THRESHOLD
            v = _post_tool(agent, _tool_round(db, out.messages, f"t{n}"), len(messages) - 1)
        assert summaries == []


def test_real_reading_and_same_turn_base_are_repriced_with_the_gap_kept():
    """Real usage; the turn base IS the usage anchor. After the projection the meters, the real readings and
    the interrupted-turn snapshot all read the re-priced size, and the turn base stays the same object."""
    gap = 6_000
    with _session(_rows(ASK)) as (db, comp, agent, summaries):
        before = _stored(db)
        idx = len(before) - 1
        provider = tc.estimate_request_tokens_rough(before[:idx], system_prompt="sys") + gap
        anchor = _real_reading(comp, agent, before[:idx], provider)
        out = _turn_start(agent, before, ASK)
        assert summaries == [] and _stubbed(out.messages) == 6, "precondition: turn start projected"

        repriced = agent._usage_anchor
        assert agent._turn_base_usage_anchor is repriced
        credit = anchor["prompt_tokens"] - repriced["prompt_tokens"]
        assert credit > 0
        assert comp.last_prompt_tokens == comp.last_real_prompt_tokens == provider - credit
        rough_prefix = estimate_messages_tokens_rough(out.messages[:idx])
        assert repriced["prompt_tokens"] - rough_prefix == anchor["prompt_tokens"] - estimate_messages_tokens_rough(
            before[:idx]), "the provider-vs-rough gap survives whole"

        agent._session_messages = out.messages
        expected = anchored_context_tokens(out.messages, repriced, charge_stale_thinking=False)
        assert gateway_context(agent, comp)["context_tokens"] == expected < provider

        _rollback_interrupted_preflight_display(agent, True)
        assert comp.last_prompt_tokens == provider - credit, "Stop must not restore the pre-projection count"

        # The next real reading replaces every recorded size.
        comp.update_from_response({"prompt_tokens": 9_999, "completion_tokens": 0, "total_tokens": 9_999})
        assert comp.last_prompt_tokens == comp.last_real_prompt_tokens == 9_999


def test_distinct_turn_base_anchor_is_repriced_on_its_own():
    with _session(_rows(ASK)) as (db, comp, agent, summaries):
        before = _stored(db)
        idx = len(before) - 1
        provider = tc.estimate_request_tokens_rough(before[:idx], system_prompt="sys") + 2_000
        _real_reading(comp, agent, before[:idx], provider, turn_base="distinct")
        turn_base = agent._turn_base_usage_anchor
        reading_before = anchored_context_tokens(before, turn_base)
        out = _turn_start(agent, before, ASK)
        assert summaries == [] and _stubbed(out.messages) == 6

        assert agent._turn_base_usage_anchor is not agent._usage_anchor
        reading_after = anchored_context_tokens(out.messages, agent._turn_base_usage_anchor)
        assert reading_after is not None and reading_after < reading_before


def _gate(agent, comp, messages: list[dict], turn_start: int, tokens: int):
    v = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None, messages=messages, active_system_prompt="sys",
        conversation_history=None, api_call_count=1, compression_attempts=0, final_response=None, failed=False,
        _turn_exit_reason=None, _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False, _last_preflight_pressure=None,
    )
    return run_preflight_compression(
        agent, v, compressor=comp, request_pressure_tokens=tokens, provider_overflow_preflight=False,
        defer_preflight=lambda _t: False, moa_prepared_request=None, system_message="sys", user_message="u",
        max_compression_attempts=3, effective_task_id="t", turn_start=turn_start,
        turn_compaction_guard=TurnCompactionGuard())


def _over_floor_session_gate(db, comp, agent, summaries, *, steer: dict | None = None):
    """The last real reading priced the old bodies and sits over the threshold; the anchored pre-API gate
    projects them away (fits by the provider's own count)."""
    before = _stored(db)
    provider = tc.estimate_request_tokens_rough(before, system_prompt="sys") + 8_000
    comp._threshold_tokens = provider - 1_000
    _real_reading(comp, agent, before, provider)
    messages = [*before, steer] if steer else before
    tokens = tc._preflight_request_tokens(agent, messages, "sys")
    assert comp.should_compress(tokens) and comp.last_real_prompt_tokens >= comp.threshold_tokens
    v = _gate(agent, comp, messages, len(before) - 1, tokens)
    assert v.action == "continue" and summaries == [] and _stubbed(v.messages) == 6
    return before, v, provider


def test_pre_api_projection_with_steer_then_failure_and_anchor_drop_never_reads_the_stale_floor():
    """A staged steer is detached while the projection commits. No response follows (provider failure), then
    a path clears the anchor with no new reading: the rough-path floor must be the re-priced real reading."""
    steer = {"role": "user", "content": "steer: also check f9", _STEER_STAGE_KEY: "st1"}
    with _session(_rows("now these")) as (db, comp, agent, summaries):
        agent._steer_undispatched_rows = [("st1", steer, [])]
        _before, v, provider = _over_floor_session_gate(db, comp, agent, summaries, steer=steer)
        assert v.messages[-1] is steer, "the steer row is reattached after the commit"
        assert agent._turn_base_usage_anchor is agent._usage_anchor
        assert anchored_context_tokens(v.messages, agent._usage_anchor) is not None, "steer stays in the delta"
        assert comp.last_real_prompt_tokens < comp.threshold_tokens < provider

        set_usage_anchor(agent, None)  # e.g. thinking-replay suppression: anchor cleared, no reading
        rough = tc._preflight_request_tokens(agent, v.messages, "sys")
        assert not comp.should_compress(_pressure_with_real_floor(comp, rough)), "stale floor resurrected"


def test_fallback_after_projection_keeps_the_repriced_anchor_for_the_next_gate():
    with _session(_rows("now these")) as (db, comp, agent, summaries):
        before, v, _provider = _over_floor_session_gate(db, comp, agent, summaries)
        threshold = comp.threshold_tokens
        comp.update_model("fallback", 40_000, base_url="https://fallback.example/v1", provider="custom")
        comp._threshold_tokens = threshold
        assert comp.last_prompt_tokens == comp.last_real_prompt_tokens == 0
        out = _post_tool(agent, _tool_round(db, v.messages, "fb"), len(before) - 1)
        assert summaries == [] and not out.end_turn
        assert anchored_context_tokens(out.messages, agent._usage_anchor) < threshold


def test_native_responses_replayable_checkpoint_declines_projection(monkeypatch):
    """Pre-checkpoint rows are omitted from native Responses wire requests, so projection must not drop the anchor."""
    with _session(_rows("now these")) as (db, comp, agent, summaries):
        before = _stored(db)
        provider = tc.estimate_request_tokens_rough(before, system_prompt="sys") + 8_000
        comp._threshold_tokens = provider - 1_000
        anchor = _real_reading(comp, agent, before, provider)
        monkeypatch.setattr(
            "agent.codex_responses_adapter.has_replayable_native_compaction_checkpoint",
            lambda _a, _m: True,
        )
        tokens = tc._preflight_request_tokens(agent, before, "sys")
        v = _gate(agent, comp, before, len(before) - 1, tokens)
        assert len(summaries) == 1 and _stubbed(v.messages) == 0
        assert agent._usage_anchor is not anchor or agent._usage_anchor["prompt_tokens"] == provider


def test_post_tool_projection_does_not_double_count_already_stamped_request_context():
    """When turn setup already stamped plugin_user_context onto api_content, post-tool projection counts it once."""
    injected = "P" * 40_000  # ~10,000 rough tokens; double-counting pushes projected pressure well over threshold
    with _session(_rows("now these")) as (db, comp, agent, summaries):
        before = _stored(db)
        user_idx = len(before) - 1
        before[user_idx]["api_content"] = f"{injected}\n\n{before[user_idx]['content']}"
        projected_rough = tc._preflight_request_tokens(
            agent,
            [m if m.get("role") != "tool" else {**m, "content": "[stub]" * 40} for m in before],
            "sys",
            anchored=False,
        )
        # Threshold sits above single-counted projected size (incl. output budget) but below double-counted (+10k).
        comp._threshold_tokens = projected_rough + 5_000
        raw_rough = tc._preflight_request_tokens(agent, before, "sys", anchored=False)
        assert comp.should_compress(raw_rough)
        out = compress_after_tool_results(
            agent, messages=before, system_message="sys", user_message="now these", active_system_prompt="sys",
            conversation_history=None, compression_attempts=0, max_compression_attempts=3, effective_task_id="t",
            final_response=None, turn_exit_reason=None, current_turn_user_idx=user_idx,
            turn_compaction_guard=TurnCompactionGuard(), plugin_user_context=injected,
        )
        assert summaries == [] and _stubbed(out.messages) == 6

