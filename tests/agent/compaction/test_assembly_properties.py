"""Generator-based Hypothesis properties for ``agent.compaction.assembly`` (zero mocks).

Every case drives the real code on generated multi-turn transcripts: tool rounds (read-only and
side-effecting, some interrupted), user steers, earlier summary carriers with rows stamped before them,
and turns left in flight. The handoff half runs the compressor's real planner, rehydration scan, head /
summary / tail assembly and in-flight restatement with a fixed summary text in place of the LLM; the
replay half runs the resume-surface cleanup on raw and assembled transcripts alike.
"""

from __future__ import annotations

import copy
import json
from itertools import pairwise
from typing import Any, Optional

import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from agent.compaction.assembly import (
    HandoffAndInflightMixin,
    _template_visible_role,
    canonicalize_replay_history,
    is_before_summary,
    mark_rows_before_summary,
    reference_handoff_would_drive_next_model_call,
    sanitize_replay_history,
    strip_dangling_tool_call_tail,
    strip_interrupted_tool_tails,
    strip_stale_dangerous_confirmations,
)
from agent.compaction.context_compressor import ContextCompressor, split_user_originated_turn
from agent.prompt_builder import STEER_DISPLAY_KIND
from session_rules.turns import (
    COMPRESSED_SUMMARY_HAS_USER_TURN_KEY,
    COMPRESSED_SUMMARY_METADATA_KEY,
    SUMMARY_PREFIX,
    _SUMMARY_END_MARKER,
    _content_text_for_contains,
)

SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=8)
_WORDS = st.lists(_WORD, min_size=1, max_size=12).map(" ".join)
_READ_ONLY_TOOLS = ("read_file", "search_files")
_SIDE_EFFECT_TOOLS = ("terminal", "write_file")
_INTERRUPTED = "[execution interrupted by user]"
_NOW = 10_000.0


# ---- generators --------------------------------------------------------------------------------


class _Ids:
    """Unique, ordered ids so every row is identifiable after assembly."""

    def __init__(self) -> None:
        self.n = 0
        self.ts = 1_000.0

    def next(self, prefix: str) -> str:
        self.n += 1
        return f"{prefix}{self.n}"

    def stamp(self) -> float:
        self.ts += 7.0
        return self.ts


def _tool_round(draw: st.DrawFn, ids: _Ids, *, answered: bool, interrupted_ok: bool) -> list[dict[str, Any]]:
    calls = []
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        name = draw(st.sampled_from(_READ_ONLY_TOOLS + _SIDE_EFFECT_TOOLS))
        calls.append({
            "id": ids.next("call_"), "type": "function",
            "function": {"name": name, "arguments": json.dumps({"path": f"src/{draw(_WORD)}.py"})},
        })
    rows: list[dict[str, Any]] = [{"role": "assistant", "content": "", "tool_calls": calls, "timestamp": ids.stamp()}]
    if not answered:
        return rows
    interrupted = interrupted_ok and draw(st.booleans())
    for call in calls:
        rows.append({
            "role": "tool", "tool_call_id": call["id"], "timestamp": ids.stamp(),
            "content": _INTERRUPTED if interrupted else f"ok {ids.next('result')} {draw(_WORDS)}",
        })
    return rows


def _user(ids: _Ids, text: str, **extra: Any) -> dict[str, Any]:
    return {"role": "user", "content": text, "timestamp": ids.stamp(), **extra}


def _assistant_text(draw: st.DrawFn, ids: _Ids) -> dict[str, Any]:
    return {"role": "assistant", "content": f"reply {ids.next('ans')} {draw(_WORDS)}", "timestamp": ids.stamp(),
            "finish_reason": "stop"}


@st.composite
def transcripts(
    draw: st.DrawFn, *, allow_summary: bool = True, allow_inflight: bool = True, allow_dangling: bool = True,
) -> list[dict[str, Any]]:
    """A template-alternating transcript: system, then turns of user ask -> tool rounds -> reply.

    Kinds of turn: a plain ask, a user steer (``display_kind`` steer row correcting the running task), an
    earlier compaction carrier (a user-role summary the model acknowledged), and a dangerous confirmation.
    The final turn may be left in flight: ending on tool results, or (*allow_dangling*) on an unanswered
    tool call, which only a stored transcript holds (a crash mid-call; resume cleans it before the agent runs).
    """
    ids = _Ids()
    rows: list[dict[str, Any]] = [{"role": "system", "content": "You are a test agent."}]
    n_turns = draw(st.integers(min_value=2, max_value=7))
    summary_at = draw(st.integers(min_value=1, max_value=n_turns - 1)) if allow_summary and draw(st.booleans()) else -1
    for turn in range(n_turns):
        last = turn == n_turns - 1
        if turn == summary_at:
            body = f"## Active Task\nsummary {ids.next('sum')} {draw(_WORDS)}"
            carrier = {
                "role": "user", "content": f"{SUMMARY_PREFIX}\n{body}\n\n{_SUMMARY_END_MARKER}",
                COMPRESSED_SUMMARY_METADATA_KEY: True, COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: True,
                "timestamp": ids.stamp(),
            }
            if draw(st.booleans()):
                # Rows stamped before the summary they were folded into (the before-summary order).
                for row in rows[1:]:
                    row["timestamp"] = row["timestamp"] - 500.0
            rows += [carrier, _assistant_text(draw, ids)]
            continue
        kind = draw(st.sampled_from(("ask", "ask", "steer", "confirm")))
        if kind == "steer" and turn > 0:
            rows.append(_user(ids, f"steer {ids.next('ask')} {draw(_WORDS)}", display_kind=STEER_DISPLAY_KIND))
        elif kind == "confirm":
            rows.append(_user(ids, f"confirm reboot {ids.next('ask')}"))
        else:
            rows.append(_user(ids, f"ask {ids.next('ask')} {draw(_WORDS)}"))
        for _ in range(draw(st.integers(min_value=0, max_value=3))):
            rows += _tool_round(draw, ids, answered=True, interrupted_ok=True)
        if last and allow_inflight:
            ending = draw(st.sampled_from(("reply", "tool_results", "dangling") if allow_dangling else ("reply", "tool_results")))
            if ending == "tool_results":
                rows += _tool_round(draw, ids, answered=True, interrupted_ok=True)
                continue
            if ending == "dangling":
                rows += _tool_round(draw, ids, answered=False, interrupted_ok=False)
                continue
        rows.append(_assistant_text(draw, ids))
    return rows


@st.composite
def compressors(draw: st.DrawFn) -> ContextCompressor:
    c = ContextCompressor(
        model="test/model", threshold_percent=0.85, protect_first_n=draw(st.integers(min_value=0, max_value=2)),
        protect_last_n=draw(st.integers(min_value=1, max_value=4)), quiet_mode=True,
        config_context_length=draw(st.sampled_from((2_000, 4_000, 16_000))), tail_mode="legacy",
    )
    c.tail_token_budget = draw(st.integers(min_value=40, max_value=1_200))
    c.min_tail_user_messages = draw(st.sampled_from((1, 1, 2)))
    return c


# ---- invariant checks --------------------------------------------------------------------------


def _visible_roles(rows: list[dict[str, Any]]) -> list[str]:
    return [role for role in map(_template_visible_role, rows) if role is not None]


def assert_alternates(rows: list[dict[str, Any]]) -> None:
    """Template-visible roles (tool rows and tool-call turns exempt) never repeat back to back."""
    roles = [r for r in _visible_roles(rows) if r != "system"]
    for prev, cur in pairwise(roles):
        assert prev != cur, roles


def assert_tool_pairs(rows: list[dict[str, Any]], *, allow_pending_tail: bool) -> None:
    """Each tool row answers a call of the tool-call turn opening its block; every other call is answered.

    Only the trailing tool-call turn may still be waiting (an in-flight round), when *allow_pending_tail*.
    """
    open_calls: Optional[set] = None
    opener = None
    for idx, row in enumerate(rows):
        role = row.get("role")
        if role == "tool":
            assert open_calls is not None, f"tool row {idx} outside a tool block"
            assert row.get("tool_call_id") in open_calls, f"orphan tool result {row.get('tool_call_id')}"
            open_calls.discard(row.get("tool_call_id"))
            continue
        if open_calls:
            raise AssertionError(f"unanswered calls {sorted(open_calls)} before row {idx}")
        open_calls, opener = None, None
        if role == "assistant" and row.get("tool_calls"):
            open_calls = {tc["id"] for tc in row["tool_calls"]}
            opener = idx
    if open_calls:
        trailing_pending = opener == len(rows) - 1 or all(r.get("role") == "tool" for r in rows[opener + 1:])
        assert allow_pending_tail and trailing_pending, f"unanswered calls {sorted(open_calls)}"


def _summary_indices(rows: list[dict[str, Any]]) -> list[int]:
    return [i for i, row in enumerate(rows) if HandoffAndInflightMixin._is_context_summary_message(row)]


def _assembled(c: ContextCompressor, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``_assemble`` for a property: examples with no compressible window are discarded."""
    compressed = _assemble(c, messages)
    assume(compressed is not None)
    assert compressed is not None
    return compressed


def _assemble(c: ContextCompressor, messages: list[dict[str, Any]]) -> Optional[list[dict[str, Any]]]:
    """The real compress() assembly path with a fixed summary text in place of the aux model."""
    plan, _pruned, start, end = c._plan_compaction_window(messages)
    if start >= end:
        return None
    scan = c._scan_window_handoffs(plan, start, end, plan[start:end])
    if not scan.turns_to_summarize:
        return None
    summary = c._with_summary_prefix(f"## Active Task\nfresh summary of {end - start} rows")
    compressed = c._assemble_compressed(plan, start, end, scan, summary)
    compressed = c._sanitize_tool_pairs(compressed)
    inflight_row = c._find_inflight_user_task(plan)
    inflight = c._task_for_restatement(plan, inflight_row)
    compressed = c._reappend_inflight_user_task(compressed, inflight)
    return c._restate_inflight_turn_requests(compressed, c._find_inflight_turn_requests(plan, inflight_row))


# ---- handoff assembly --------------------------------------------------------------------------

# What a live compaction sees: interrupted rounds and in-flight turns, but never an unanswered trailing call.
_LIVE = transcripts(allow_dangling=False)


@SETTINGS
@given(messages=_LIVE, c=compressors())
def test_assembly_keeps_alternation_tool_pairs_and_one_summary(messages, c):
    original = copy.deepcopy(messages)
    assert_alternates(messages)
    compressed = _assemble(c, messages)
    assert messages == original, "assembly mutated its input transcript"
    assume(compressed is not None)
    assert compressed is not None

    assert compressed[0]["role"] == "system"
    assert_alternates(compressed)
    assert_tool_pairs(compressed, allow_pending_tail=True)
    # Exactly one handoff: earlier carriers are folded, never re-emitted next to the fresh one.
    summaries = _summary_indices(compressed)
    assert len(summaries) == 1, [compressed[i].get("content", "")[:60] for i in summaries]
    # The before-summary order is a summarizer-window mark only: never assembled.
    assert not any(is_before_summary(row) for row in compressed)


@SETTINGS
@given(messages=_LIVE, c=compressors())
def test_assembly_never_drops_the_current_user_turn(messages, c):
    plan, _pruned, _start, _end = c._plan_compaction_window(messages)
    inflight = c._find_inflight_user_task(plan)
    assume(inflight is not None)
    assert inflight is not None
    compressed = _assembled(c, messages)

    ask = _content_text_for_contains(inflight.get("content")).strip()
    carrier_idx = _summary_indices(compressed)[-1]
    _, _, after_marker = _content_text_for_contains(compressed[carrier_idx].get("content")).partition(_SUMMARY_END_MARKER)
    actionable: list[str] = [after_marker]
    actionable += [
        _content_text_for_contains(row.get("content")) for row in compressed[carrier_idx + 1:] if row.get("role") == "user"
    ]
    assert any(ask in text for text in actionable), (ask, [r.get("content", "")[:80] for r in compressed])
    # The ask is owed an answer, so the handoff alone must not be what drives the next call.
    assert not reference_handoff_would_drive_next_model_call(compressed)


@SETTINGS
@given(messages=transcripts(allow_summary=True, allow_inflight=False))
def test_rows_marked_before_a_summary_are_copies_and_only_older_rows(messages):
    carriers = _summary_indices(messages)
    assume(carriers)
    summary = messages[carriers[-1]]
    lead = messages[1:carriers[-1]]
    before = copy.deepcopy(lead)
    marked = mark_rows_before_summary(lead, summary)
    assert lead == before, "marking mutated the transcript rows"
    assert len(marked) == len(lead)
    for row, copy_ in zip(lead, marked):
        if is_before_summary(copy_):
            assert row["timestamp"] <= summary["timestamp"]
        assert {k: v for k, v in copy_.items() if k != "_before_previous_summary"} == row


@SETTINGS
@given(messages=transcripts())
def test_split_user_originated_turn_is_reexported_for_pinned_plugins(messages):
    """The pinned catalog name keeps its contract: a plain user row is its own live view, no handoff."""
    for row in messages:
        if row.get("role") == "user" and not row.get(COMPRESSED_SUMMARY_METADATA_KEY):
            handoff, live = split_user_originated_turn(row)
            assert handoff is None and live is not None


# ---- replay cleanup ----------------------------------------------------------------------------


@SETTINGS
@given(messages=transcripts(allow_summary=False))
def test_replay_cleanup_resolves_every_tool_pair_and_keeps_user_rows(messages):
    original = copy.deepcopy(messages)
    cleaned = canonicalize_replay_history(messages, now=_NOW)
    assert messages == original, "replay cleanup mutated its input"
    assert_tool_pairs(cleaned, allow_pending_tail=False)
    assert not any(row.get("role") == "tool" and row.get("content") == _INTERRUPTED for row in cleaned)
    # User rows are redacted in place, never removed or reordered (alternation rests on them).
    assert [r["timestamp"] for r in cleaned if r["role"] == "user"] == [r["timestamp"] for r in messages if r["role"] == "user"]
    assert_alternates(cleaned)


@SETTINGS
@given(messages=transcripts(), now=st.floats(min_value=0, max_value=20_000))
def test_replay_cleanup_is_idempotent(messages, now):
    # Compare against ONE first pass: a recovered dangling call is stamped with the clock at recovery.
    once = canonicalize_replay_history(messages, now=now)
    assert canonicalize_replay_history(once, now=now) == once
    for strip in (sanitize_replay_history, strip_interrupted_tool_tails, strip_dangling_tool_call_tail):
        stripped = strip(messages)
        assert strip(stripped) == stripped
    expired = strip_stale_dangerous_confirmations(messages, now=now)
    assert strip_stale_dangerous_confirmations(expired, now=now) == expired


def _carrier_rides_interrupted_read_only_block(rows: list[dict[str, Any]]) -> bool:
    """The summary merged onto a tool-call turn whose read-only round was interrupted (see the xfail below)."""
    for idx in _summary_indices(rows):
        calls = rows[idx].get("tool_calls") or []
        names = {tc["function"]["name"] for tc in calls}
        results = []
        for row in rows[idx + 1:]:
            if row.get("role") != "tool":
                break
            results.append(row)
        if calls and names <= set(_READ_ONLY_TOOLS) and any(r.get("content") == _INTERRUPTED for r in results):
            return True
    return False


@SETTINGS
@given(messages=_LIVE, c=compressors())
def test_replay_cleanup_after_assembly_keeps_the_invariants(messages, c):
    compressed = _assembled(c, messages)
    cleaned = canonicalize_replay_history(compressed, now=_NOW)
    assert canonicalize_replay_history(cleaned, now=_NOW) == cleaned
    assert_alternates(cleaned)
    assert_tool_pairs(cleaned, allow_pending_tail=False)
    assert len(_summary_indices(cleaned)) == 1


def test_replay_cleanup_keeps_a_summary_merged_onto_an_interrupted_read_only_round():
    """Smallest witness the generator found: the head ends on a user ask and the tail opens on an
    interrupted read-only round, so the summary merges onto that tool-call turn; resume cleanup keeps
    that block (its interrupted result rewritten) so the handoff survives."""
    def call(i: int) -> dict[str, Any]:
        return {"role": "assistant", "content": "", "timestamp": 1000.0 + i, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}

    messages = [
        {"role": "system", "content": "You are a test agent."},
        {"role": "user", "content": "ask one", "timestamp": 1001.0},
        call(2), {"role": "tool", "tool_call_id": "call_2", "content": "ok", "timestamp": 1003.0},
        call(4), {"role": "tool", "tool_call_id": "call_4", "content": _INTERRUPTED, "timestamp": 1005.0},
        {"role": "assistant", "content": "reply five", "timestamp": 1006.0, "finish_reason": "stop"},
        {"role": "user", "content": "ask six", "timestamp": 1007.0},
        {"role": "assistant", "content": "reply seven", "timestamp": 1008.0, "finish_reason": "stop"},
    ]
    c = ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=1, protect_last_n=1,
                          quiet_mode=True, config_context_length=2_000, tail_mode="legacy")
    c.tail_token_budget = 40
    compressed = _assemble(c, messages)
    assert compressed is not None and _carrier_rides_interrupted_read_only_block(compressed)
    cleaned = canonicalize_replay_history(compressed, now=_NOW)
    assert len(_summary_indices(cleaned)) == 1
    assert_alternates(cleaned)
    assert_tool_pairs(cleaned, allow_pending_tail=False)
    assert not any(row.get("content") == _INTERRUPTED for row in cleaned)


def test_replay_cleanup_keeps_a_summary_merged_onto_a_dangling_read_only_tail():
    """The same handoff on an unanswered read-only call at the very end: answered as did-not-complete, not dropped."""
    summary = {"role": "assistant", "content": SUMMARY_PREFIX + "\nwork so far", COMPRESSED_SUMMARY_METADATA_KEY: True,
               "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
    history = [{"role": "system", "content": "sys"}, {"role": "user", "content": "ask"}, summary]
    cleaned = canonicalize_replay_history(history, now=_NOW)
    assert len(_summary_indices(cleaned)) == 1
    assert_tool_pairs(cleaned, allow_pending_tail=False)
    assert cleaned[-1]["role"] == "tool" and cleaned[-1]["tool_call_id"] == "call_9"
