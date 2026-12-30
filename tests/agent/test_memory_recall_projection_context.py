"""The post-tool projection fit counts the turn context the next request actually adds (r21 hold: suppressed recall overcount).

A turn's current user row is stamped by its first request (``api_content``): recall the model can already see is left out, and
the token estimate prices the stamp in place of the content. When the post-tool gate considers projecting old tool results
instead of summarizing, it must add only what the NEXT request adds beyond that stamp; never the whole turn context again
(an extra LLM summary where the projection fits), never nothing when the request does add context (an overflowing request).

The oracle is independent of the gate's own accounting: the projection the prune would commit, sent through the real
``build_api_messages`` (the bytes the provider receives) and measured with the gate's estimator. Real turn prologue, real
``ContextCompressor``; only the summary pass (``agent._compress_context``) is a recording stand-in.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from typing import Any
from unittest.mock import patch

import pytest

from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from agent.compaction.context_compressor import ContextCompressor
from agent.memory_manager import MemoryManager
from agent.compaction.turn.preflight_flow import compress_after_tool_results
from tests.agent.test_memory_recall_effective_request import _Codex

A, B, C = "- channel 36", "- firmware 2.1", "- band 5 GHz"
PLUGIN = "PLUGIN CONTEXT: " + "router telemetry ok; " * 400  # ~2,000 rough tokens
ASK = "now compare these captures"


def _pair(cid: str, body: str) -> list[dict]:
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": cid})}}]},
            {"role": "tool", "tool_call_id": cid, "content": body}]


def _turn(history_recall: str, recall: str, plugin: str, *, ask: Any = ASK) -> Any:
    history: list = []
    if history_recall:
        older = _Codex([], history_recall, "OLDER ASK: router-7 drops on 5 GHz", native=False)
        older.responses_input()
        history = older.finish("Pinned it.")
    history = [*history, {"role": "user", "content": "read them"}]
    for i in range(7):
        history += _pair(f"o{i}", f"OLD{i} " + "x" * 12_000)
    history.append({"role": "assistant", "content": "delivered"})
    import functools

    from tests.agent import test_memory_recall_effective_request as harness

    build = functools.partial(harness._build, summarize_user_message_for_log=lambda _m: "[turn]")  # list asks log a label
    with patch("agent.turn_context._collect_pre_llm_call_context", return_value=plugin), patch.object(harness, "_build", build), \
            patch.object(MemoryManager, "describe_recall", return_value="recalled"):
        turn = _Codex(history, recall, ask, native=False)
        turn.responses_input()  # the turn's first request stamps the current row
    return turn


def _compressor(threshold: int) -> ContextCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000):
        comp = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1, protect_last_n=4)
    comp._threshold_tokens = threshold
    return comp


_DBS: dict[str, Any] = {}


def _db() -> Any:
    """This test's SQLite store (the test HERMES_HOME): the projection holds its compression lock like the real loop."""
    import os
    from pathlib import Path

    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    home = os.environ["HERMES_HOME"]
    if home not in _DBS:
        db = _DBS[home] = open_persistence(profile_scope(home=Path(home)), eager=True)
        db.sessions.create(NewSession(session_id="s", source="cli"))
    return _DBS[home]


def _arm(agent: Any, comp: Any, summaries: list) -> None:
    def _summary(messages, _system, **_kw):
        summaries.append(list(messages))
        return [messages[0], {"role": "user", "content": "[summary]"}, messages[-1]], "sys"

    db = _db()
    comp.bind_session_state(session_db=db, session_id="s", persistence=db)
    agent.context_compressor, agent._compress_context, agent.persistence, agent._session_db, agent.session_id = comp, _summary, db, db, "s"
    # the gate and the oracle price rows with the same (chat completions) estimator; the stamp is already on the row
    agent.api_mode, agent.provider, agent.base_url = "chat_completions", "openrouter", "https://openrouter.ai/api/v1"
    for name, value in dict(_compression_feasibility_checked=True, _emit_status=lambda _m: None, compression_idle_compact_after_seconds=0,
                            max_compression_attempts=3, _current_turn_message_uid=None, _usage_anchor=None, _turn_base_usage_anchor=None,
                            _turn_preflight_display_snapshot=None, _safe_print=lambda *_a: None, _warn_context_overflow_blocked=lambda *_a, **_k: None,
                            max_tokens=4096, compression_checkpoint_required=False).items():
        setattr(agent, name, value)


def _tokens(agent: Any, rows: list[dict]) -> int:
    from agent import turn_context as tc

    return tc._preflight_request_tokens(agent, rows, "sys", anchored=False)


def _wire(turn: Any, rows: list[dict], plugin: str) -> list[dict]:
    """The request the provider receives for ``rows`` (a copy: the stamp and the turn's recall state are left alone)."""
    from agent.turn_context import build_api_messages

    rows = copy.deepcopy(rows)
    idx = max(i for i, m in enumerate(rows) if m.get("role") == "user")
    wire, _ = build_api_messages(turn.agent, rows, current_turn_user_idx=idx, ext_prefetch_cache=turn.ctx.ext_prefetch_cache,
                                 plugin_user_context=plugin, active_system_prompt="sys", recall_state=copy.deepcopy(turn.ctx.turn_recall))
    return wire


def _text(content: Any) -> str:
    return "".join(p.get("text", "") for p in content) if isinstance(content, list) else (content or "")


def _oracle(turn: Any, rows: list[dict], plugin: str) -> tuple[int, int]:
    """(tokens of the request after the projection the prune commits, its current row's added characters): the projected
    rows with the current row replaced by the bytes build_api_messages actually sends, priced like the gate prices rows."""
    _arm(turn.agent, _compressor(10 ** 6), [])
    idx = max(i for i, m in enumerate(rows) if m.get("role") == "user")
    projected, _ = _compressor(10 ** 6).prune_tool_results_only(copy.deepcopy(rows), cold_cache=True, turn_start=idx)
    assert any("full result:" in str(m.get("content")) for m in projected if m.get("role") == "tool")
    sent = _wire(turn, projected, plugin)[-1]["content"]
    row = rows[idx]
    stamp = row["api_content"] if isinstance(row.get("api_content"), str) else row.get("content")
    actual = [*projected[:idx], {k: v for k, v in projected[idx].items() if k != "api_content"} | {"content": sent}, *projected[idx + 1:]]
    return _tokens(turn.agent, actual), len(_text(sent)) - len(_text(stamp))


def _gate(turn: Any, rows: list[dict], threshold: int, plugin: str) -> tuple[int, Any]:
    summaries: list = []
    comp = _compressor(threshold)
    _arm(turn.agent, comp, summaries)
    rows = copy.deepcopy(rows)
    idx = max(i for i, m in enumerate(rows) if m.get("role") == "user")
    assert comp.should_compress(_tokens(turn.agent, rows))
    v = compress_after_tool_results(
        turn.agent, messages=rows, system_message="sys", user_message=ASK, active_system_prompt="sys", conversation_history=None,
        compression_attempts=0, max_compression_attempts=3, effective_task_id="t", final_response=None, turn_exit_reason=None,
        current_turn_user_idx=idx, turn_compaction_guard=TurnCompactionGuard(), plugin_user_context=plugin,
        ext_prefetch_cache=turn.ctx.ext_prefetch_cache, **_state(compress_after_tool_results, turn))
    return len(summaries), v


def _state(fn: Any, turn: Any) -> dict:
    """The turn's recall state for the shared decision (absent before it existed: the red control runs the same scenario)."""
    import inspect

    params = inspect.signature(fn).parameters
    wanted = (("recall_state", turn.ctx.turn_recall),) if fn is compress_after_tool_results else \
        (("recall_state", turn.ctx.turn_recall), ("agent", turn.agent))
    return {k: v for k, v in wanted if k in params}


TOL = 32  # the prune's archive pointers vary by a few rough tokens between two independent projections


def _sweep(turn: Any, rows: list[dict], plugin: str, *, exact: bool = True) -> dict:
    """Decisions at thresholds around the oracle's boundary: commit exactly where the actual next request fits (outside the
    pointer-noise band), never commit where it does not, and count exactly the characters the next request adds."""
    oracle, added = _oracle(turn, rows, plugin)
    again, _ = _oracle(turn, rows, plugin)
    assert abs(again - oracle) <= TOL // 2, (again, oracle)
    if exact:
        assert _counted_chars(turn, rows, plugin) == added
    out = {}
    for k in (-600, -TOL, TOL, 600, 2_400):
        threshold = oracle + k
        comp = _compressor(threshold)
        fits = not comp.should_compress(oracle)
        summarized, v = _gate(turn, rows, threshold, plugin)
        committed = summarized == 0
        assert not committed or fits or k > 0, (k, "committed a projection whose actual request does not fit")
        if exact:
            assert committed == fits, (k, oracle, added)
        if committed:  # what goes out after the committed projection is what the oracle measured
            sent = _wire(turn, v.messages, plugin)[-1]["content"]
            idx = max(i for i, m in enumerate(v.messages) if m.get("role") == "user")
            actual = [*v.messages[:idx], {k: x for k, x in v.messages[idx].items() if k != "api_content"} | {"content": sent},
                      *v.messages[idx + 1:]]
            assert abs(_tokens(turn.agent, actual) - oracle) <= TOL // 2
        out[k] = committed
    return {"oracle": oracle, "added": added, "decisions": out}


def _counted_chars(turn: Any, rows: list[dict], plugin: str) -> int:
    """Characters of turn context the gate adds to the measured rows (its request_context)."""
    from agent.compaction.turn.preflight_flow import _unstamped_request_context

    idx = max(i for i, m in enumerate(rows) if m.get("role") == "user")
    return len(_unstamped_request_context(copy.deepcopy(rows), idx, turn.ctx.ext_prefetch_cache, plugin,
                                          **_state(_unstamped_request_context, turn)))


def _current(turn: Any) -> dict:
    return turn.ctx.messages[turn.ctx.current_turn_user_idx]


@pytest.mark.parametrize("suppressed", ["none", "partial", "full"])
@pytest.mark.parametrize("plugin", [PLUGIN, ""], ids=["plugin", "no-plugin"])
def test_post_tool_projection_counts_only_what_the_next_request_adds(suppressed, plugin):
    history = {"none": "", "partial": A, "full": f"{A}\n{B}"}[suppressed]
    turn = _turn(history, f"{A}\n{B}", plugin)
    stamp = _current(turn).get("api_content") or ""
    assert (A in stamp, B in stamp) == {"none": (True, True), "partial": (False, True), "full": (False, False)}[suppressed]
    r = _sweep(turn, turn.ctx.messages, plugin)
    assert r["added"] == 0 and r["decisions"][-600] is False and r["decisions"][600] is True
    assert _sweep(turn, turn.ctx.messages, plugin)["decisions"] == r["decisions"]  # a retry decides the same


def test_recall_the_stamp_lacks_is_counted_when_the_next_request_adds_it():
    """A compaction drops the older row whose copy suppressed A: the next request appends A's block, so it is counted."""
    turn = _turn(A, f"{A}\n{B}", PLUGIN)
    older = next(m for m in turn.ctx.messages if m.get("role") == "user" and "OLDER ASK" in str(m.get("content")))
    rows = [m for m in turn.ctx.messages if m is not older]
    r = _sweep(turn, rows, PLUGIN)
    assert r["added"] > 0  # genuine incremental context
    assert r["decisions"][-600] is False and r["decisions"][600] is True


def test_facts_inserted_around_a_stamped_fact_count_only_the_inserted_text():
    """History showed B and D, so the stamp's block holds A and a long C; the compaction drops that history, and the next
    request rewrites the block as A, B, C, D (the recall's order). Only B and D are new: the long C is already priced."""
    d, long_c = "- region eu-west", "- band 5 GHz " + "with a long capture note; " * 160
    turn = _turn(f"{B}\n{d}", f"{A}\n{B}\n{long_c}\n{d}", PLUGIN)
    stamp = _current(turn).get("api_content") or ""
    assert A in stamp and long_c in stamp and B not in stamp and d not in stamp
    older = next(m for m in turn.ctx.messages if m.get("role") == "user" and "OLDER ASK" in str(m.get("content")))
    rows = [m for m in turn.ctx.messages if m is not older]
    r = _sweep(turn, rows, PLUGIN)  # counts exactly the added characters, commits exactly where the request fits
    assert 0 < r["added"] < len(long_c)


def _paste(lines: int) -> str:
    return "paste: " + "".join(f"same log line {i % 3}\n" for i in range(lines))


def test_a_repetitive_paste_with_several_separated_insertions_counts_exactly():
    """Three facts land between three stamped ones (A B C D E F, the stamp holding A C E) under a long repetitive paste:
    exactly their characters are counted, none of the paste and none of the stamped facts."""
    d, e, f = "- region eu-west", "- capture note " + "long note; " * 200, "- uplink 1 Gbps"
    turn = _turn(f"{B}\n{d}\n{f}", f"{A}\n{B}\n{C}\n{d}\n{e}\n{f}", PLUGIN, ask=_paste(2_000))
    stamp = _current(turn).get("api_content") or ""
    assert all(x in stamp for x in (A, C, e)) and not any(x in stamp for x in (B, d, f))
    older = next(m for m in turn.ctx.messages if m.get("role") == "user" and "OLDER ASK" in str(m.get("content")))
    r = _sweep(turn, [m for m in turn.ctx.messages if m is not older], PLUGIN)
    assert r["added"] == sum(len(x) + 1 for x in (B, d, f))


def test_the_increment_compares_only_the_recall_block_never_the_users_text():
    """The increment is decided on the stamp's own recall block (stamp_extension's owner), so its cost does not grow with
    the user's text: a 20,000-line repetitive paste contributes no lines to the comparison."""
    from agent import memory_context

    seen: list[int] = []

    def _counting(lines=()):
        lines = list(lines)
        seen.append(len(lines))
        return Counter(lines)

    d = "- region eu-west"
    turn = _turn(f"{B}\n{d}", f"{A}\n{B}\n{C}\n{d}", PLUGIN, ask=_paste(20_000))
    older = next(m for m in turn.ctx.messages if m.get("role") == "user" and "OLDER ASK" in str(m.get("content")))
    rows = [m for m in turn.ctx.messages if m is not older]
    with patch.object(memory_context, "Counter", _counting):
        counted = _counted_chars(turn, rows, PLUGIN)
    assert counted == len(B) + len(d) + 2
    assert seen and max(seen) < 50, seen


def test_context_changed_since_the_stamp_is_not_counted_twice():
    """The plugin returned different context after the stamp: the stamp is what is sent, so nothing is added."""
    turn = _turn(A, f"{A}\n{B}", PLUGIN)
    r = _sweep(turn, turn.ctx.messages, "OTHER PLUGIN CONTEXT " * 300)
    assert r["added"] == 0


def test_a_row_without_a_stamp_keeps_the_conservative_fallback():
    """No stamp (a caller that bypassed it, a refused store): what the request adds is uncertain; the whole turn context is
    counted as before, so the gate may summarize but never commits a projection whose request does not fit."""
    turn = _turn(A, f"{A}\n{B}", PLUGIN)
    rows = copy.deepcopy(turn.ctx.messages)
    rows[turn.ctx.current_turn_user_idx].pop("api_content", None)
    _sweep(turn, rows, PLUGIN, exact=False)
    from agent.compaction.turn.preflight_flow import _unstamped_request_context
    from agent.memory_context import compose_multimodal_context_part  # the canonical owner

    ctx = _unstamped_request_context(rows, turn.ctx.current_turn_user_idx, turn.ctx.ext_prefetch_cache, PLUGIN,
                                     **_state(_unstamped_request_context, turn))
    assert ctx == compose_multimodal_context_part(turn.ctx.ext_prefetch_cache, PLUGIN)


def test_a_list_row_with_partially_suppressed_recall():
    turn = _turn(A, f"{A}\n{B}", PLUGIN, ask=[{"type": "text", "text": ASK}])
    r = _sweep(turn, turn.ctx.messages, PLUGIN)
    assert r["added"] == 0


def test_genuine_overflow_still_summarizes():
    turn = _turn(A, f"{A}\n{B}", PLUGIN)
    oracle, _ = _oracle(turn, turn.ctx.messages, PLUGIN)
    summarized, v = _gate(turn, turn.ctx.messages, oracle - 1_000, PLUGIN)
    assert summarized == 1 and not any("full result:" in str(m.get("content")) for m in v.messages if m.get("role") == "tool")


def test_the_decision_leaves_the_turn_state_and_the_row_alone():
    turn = _turn(A, f"{A}\n{B}", PLUGIN)
    from agent.compaction.turn.preflight_flow import _unstamped_request_context

    older = next(m for m in turn.ctx.messages if m.get("role") == "user" and "OLDER ASK" in str(m.get("content")))
    rows = copy.deepcopy([m for m in turn.ctx.messages if m is not older])  # a projection the turn has not judged yet
    before_rows, before_state = copy.deepcopy(rows), copy.deepcopy(turn.ctx.turn_recall)
    idx = max(i for i, m in enumerate(rows) if m.get("role") == "user")
    assert _unstamped_request_context(rows, idx, turn.ctx.ext_prefetch_cache, PLUGIN, **_state(_unstamped_request_context, turn))
    assert rows == before_rows
    assert (turn.ctx.turn_recall.sends, turn.ctx.turn_recall.left_out, turn.ctx.turn_recall.judge, turn.ctx.turn_recall._memo) == \
        (before_state.sends, before_state.left_out, before_state.judge, before_state._memo)


def test_the_loop_hands_the_turns_recall_state_to_the_post_tool_gate(monkeypatch):
    """Through the loop's own phase runner (loop-state fields by parameter name) into the real tool round, up to the gate."""
    import contextlib
    from types import SimpleNamespace

    import agent.turn_tool_round as round_module
    from agent.conversation_loop import _run_phase
    from agent.memory_context import TurnRecall

    class _Gate(Exception):
        pass

    seen = {}

    def _capture(_agent, **kwargs):
        seen.update(kwargs)
        raise _Gate

    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="read_file", arguments="{}"))
    monkeypatch.setattr(round_module, "validate_tool_calls", lambda *_a, **_k: SimpleNamespace(action="ok", mixed_invalid_batch=False))
    monkeypatch.setattr(round_module, "repair_turn_tool_ids", lambda *_a, **_k: None)
    monkeypatch.setattr(round_module, "stage_tool_call_message", lambda *_a, **_k: ({"role": "assistant", "content": "", "tool_calls": []}, True))
    monkeypatch.setattr(round_module, "_maybe_prepare_tool_batch", lambda *_a, **_k: None)
    monkeypatch.setattr(round_module, "compress_after_tool_results", _capture)
    monkeypatch.setattr("agent.tool_attempts.record_tool_attempts", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_harness.finish_tool_round", lambda *_a, **_k: None)
    agent = SimpleNamespace(quiet_mode=True, verbose_logging=False, valid_tool_names={"read_file"}, session_id="s",
                            _deduplicate_tool_calls=lambda c: c, _cap_delegate_task_calls=lambda c: c,
                            _flush_messages_to_session_db=lambda *_a: True, stream_delta_callback=None,
                            _execute_tool_calls=lambda _m, msgs, *_a: msgs.append({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
                            _tool_guardrail_halt_decision=None, _turn_tools_disabled=False, _incremental_persistence_failed=False, _stream_needs_break=False,
                            iteration_budget=SimpleNamespace(refund=lambda: None))
    recall = TurnRecall()
    state = SimpleNamespace(
        assistant_message=SimpleNamespace(content="", tool_calls=[call]), finish_reason="tool_calls", messages=[], conversation_history=[],
        api_call_count=1, effective_task_id="t", user_message="u", system_message="", active_system_prompt="", compression_attempts=0,
        max_compression_attempts=3, final_response=None, failed=False, _turn_exit_reason=None, truncated_tool_call_retries=0,
        current_turn_user_idx=0, turn_compaction_guard=TurnCompactionGuard(), _plugin_user_context="P", _ext_prefetch_cache="- r",
        _turn_recall=recall, truncated_response_parts=[])
    with pytest.raises(_Gate):
        _run_phase(round_module.run_tool_round, agent, state)
    assert seen["recall_state"] is recall and seen["plugin_user_context"] == "P" and seen["ext_prefetch_cache"] == "- r"
