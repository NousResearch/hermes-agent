"""Hypothesis property tests for summary-error, salvage, and budget helpers (zero mocks)."""

from __future__ import annotations

from types import SimpleNamespace

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.context_compressor_budget import (
    _append_text_to_content,
    _bullets,
    _compact_fallback_turn,
    _dedupe_append,
    _estimate_msg_budget_tokens,
    _is_text_only_content,
    _pending_tool_round,
    resolve_model_threshold,
)
from agent.compaction.context_compressor_salvage import (
    _fresh_compaction_message_copy,
    _strip_persistence_markers,
    drop_shadowed_checkpoints,
    salvage_grown_transcript,
    stamp_db_persisted_markers,
)
from agent.compaction.context_compressor_summary_errors import (
    _TIMEOUT_COOLDOWN_LADDER,
    _is_summary_refusal,
    _next_timeout_cooldown,
    _short_error_text,
)
from session_rules.turns import _DB_PERSISTED_MARKER


@given(steps=st.integers(min_value=1, max_value=20))
def test_timeout_cooldown_ladder_is_monotonic_and_capped(steps: int):
    stub = SimpleNamespace()
    rungs = [_next_timeout_cooldown(stub) for _ in range(steps)]
    assert rungs == sorted(rungs)
    assert all(r in _TIMEOUT_COOLDOWN_LADDER for r in rungs)
    if steps >= len(_TIMEOUT_COOLDOWN_LADDER):
        assert rungs[-1] == _TIMEOUT_COOLDOWN_LADDER[-1]


@given(msg=st.text(min_size=0, max_size=600), limit=st.integers(min_value=10, max_value=300))
def test_short_error_text_respects_limit_and_is_nonempty(msg: str, limit: int):
    out = _short_error_text(RuntimeError(msg), limit=limit)
    assert out
    assert len(out) <= max(limit, len("RuntimeError"))


@given(body=st.text(min_size=0, max_size=200))
def test_summary_with_section_headings_is_never_classified_as_refusal(body: str):
    content = f"I cannot see earlier turns.\n## Goal\n{body}"
    assert not _is_summary_refusal(content)


@given(
    n_msgs=st.integers(min_value=1, max_value=12),
    checkpoint_indices=st.lists(st.integers(min_value=0, max_value=11), max_size=6),
)
def test_drop_shadowed_checkpoints_is_idempotent(n_msgs: int, checkpoint_indices: list[int]):
    msgs: list[dict] = []
    for i in range(n_msgs):
        msg: dict = {"role": "assistant" if i % 2 == 1 else "user", "content": f"m{i}"}
        if i in checkpoint_indices and msg["role"] == "assistant":
            msg["codex_reasoning_items"] = [{"type": "compaction", "id": f"c{i}"}, {"type": "reasoning", "text": "ok"}]
        msgs.append(msg)
    drop_shadowed_checkpoints(msgs)
    snapshot = [dict(m) for m in msgs]
    second = drop_shadowed_checkpoints(msgs)
    assert second == []
    assert msgs == snapshot


@given(n=st.integers(min_value=0, max_value=10))
def test_stamp_then_strip_persistence_markers_roundtrips(n: int):
    msgs = [{"role": "user", "content": f"u{i}"} for i in range(n)]
    stamp_db_persisted_markers(msgs)
    assert all(m.get(_DB_PERSISTED_MARKER) is True for m in msgs)
    copies = [_fresh_compaction_message_copy(m) for m in msgs]
    assert all(_DB_PERSISTED_MARKER not in c for c in copies)
    assert all(m.get(_DB_PERSISTED_MARKER) is True for m in msgs)
    _strip_persistence_markers(msgs)
    assert all(_DB_PERSISTED_MARKER not in m for m in msgs)


@given(
    extra_text=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=0, max_size=400),
)
def test_estimate_msg_budget_tokens_is_monotonic_in_content_length(extra_text: str):
    base = {"role": "user", "content": "hello"}
    longer = {"role": "user", "content": "hello" + extra_text}
    t_base = _estimate_msg_budget_tokens(base)
    t_longer = _estimate_msg_budget_tokens(longer)
    assert t_base >= 10
    assert t_longer >= t_base


@given(
    items=st.lists(st.text(min_size=0, max_size=40), max_size=25),
    limit=st.integers(min_value=1, max_value=10),
)
def test_dedupe_append_and_bullets_respect_limit_and_uniqueness(items: list[str], limit: int):
    acc: list[str] = []
    for item in items:
        _dedupe_append(acc, item, limit=limit)
    assert len(acc) <= limit
    assert len(acc) == len(set(acc))
    rendered = _bullets(items, limit=limit)
    if acc:
        assert rendered == "\n".join(f"- {x}" for x in acc)
    else:
        assert rendered == "None."


@given(
    default=st.floats(min_value=0.1, max_value=0.95, allow_nan=False, allow_infinity=False),
    bare_val=st.floats(min_value=0.1, max_value=0.95, allow_nan=False, allow_infinity=False),
    scoped_val=st.floats(min_value=0.1, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_resolve_model_threshold_prefers_provider_scoped_over_bare(
    default: float, bare_val: float, scoped_val: float
):
    thresholds = {"claude": bare_val, "anthropic:claude": scoped_val}
    assert resolve_model_threshold("claude-4", thresholds, default, provider="anthropic") == scoped_val
    assert resolve_model_threshold("claude-4", thresholds, default, provider="openrouter") == bare_val
    assert resolve_model_threshold("unrelated-model", thresholds, default, provider="anthropic") == default


@given(
    n_tools=st.integers(min_value=0, max_value=5),
    trailing_users=st.integers(min_value=0, max_value=3),
    answered=st.booleans(),
)
def test_pending_tool_round_detects_unanswered_trailing_tools(
    n_tools: int, trailing_users: int, answered: bool
):
    msgs = [{"role": "user", "content": "start"}, {"role": "assistant", "content": ""}]
    tool_start = len(msgs)
    for i in range(n_tools):
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
    if answered:
        msgs.append({"role": "assistant", "content": "done"})
    for j in range(trailing_users):
        msgs.append({"role": "user", "content": f"steer {j}"})
    r = _pending_tool_round(msgs)
    if answered or n_tools == 0:
        assert len(r) == 0
    else:
        assert list(r) == list(range(tool_start, tool_start + n_tools))


@given(
    text=st.text(min_size=0, max_size=200),
    suffix=st.text(min_size=1, max_size=40),
    prepend=st.booleans(),
)
def test_append_text_to_content_preserves_text_only_property(text: str, suffix: str, prepend: bool):
    out_str = _append_text_to_content(text, suffix, prepend=prepend)
    assert isinstance(out_str, str)
    assert _is_text_only_content(out_str)
    out_list = _append_text_to_content([{"type": "text", "text": text}], suffix, prepend=prepend)
    assert isinstance(out_list, list)
    assert _is_text_only_content(out_list)
    assert len(out_list) == 2


@given(
    secret_tail=st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=12, max_size=24),
)
def test_compact_fallback_turn_redacts_github_tokens(secret_tail: str):
    token = f"ghp_{secret_tail}"
    rendered = _compact_fallback_turn(f"using token {token} now")
    assert token not in rendered
    assert "***" in rendered or "[REDACTED]" in rendered


def test_salvage_grown_transcript_strictly_shrinks_or_returns_none():
    orig = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    big_tool = {"role": "tool", "tool_call_id": "t0", "content": "x" * 10_000}
    cand = [{"role": "user", "content": "hi"}, big_tool, {"role": "tool", "tool_call_id": "t1", "content": "a"}, {"role": "tool", "tool_call_id": "t2", "content": "b"}]
    # Tight budget smaller than pruned output -> None; generous budget -> shrunk copy
    assert salvage_grown_transcript(orig, cand, budget=1) is None
    shrunk = salvage_grown_transcript(orig, cand, budget=500)
    assert shrunk is not None
    assert shrunk[1]["content"] != big_tool["content"]
