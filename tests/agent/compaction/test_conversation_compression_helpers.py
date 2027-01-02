"""Hypothesis property tests for attempt ownership, feasibility, and user-anchor helpers (zero mocks)."""

from __future__ import annotations

from types import SimpleNamespace

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.transcript_anchors import (
    _ensure_compressed_has_user_turn,
    _is_real_user_message,
    _pruned_skill_reload_notice,
    _stamp_scoped_twins,
    conversation_history_after_compression,
)
from agent.compaction.attempt import (
    _claim_compressor_attempt, _compressor_attempt_is_current, _snapshot_compressor_attempt_state,
)
from agent.compaction._feasibility import _direct_messages_for_pre_compress_memory, _emit_feasibility_notice


class _PluginEngine:
    """A plain third-party engine: its attempt ownership is kept beside it."""


@given(n_claims=st.integers(min_value=2, max_value=10))
def test_only_latest_claimed_attempt_is_current(n_claims: int):
    comp = _PluginEngine()
    tokens = [_claim_compressor_attempt(comp) for _ in range(n_claims)]
    for t in tokens[:-1]:
        assert not _compressor_attempt_is_current(comp, t)
    assert _compressor_attempt_is_current(comp, tokens[-1])


@given(
    n_user=st.integers(min_value=0, max_value=5),
    n_tool=st.integers(min_value=0, max_value=5),
)
def test_direct_messages_for_pre_compress_memory_excludes_tools_and_system(n_user: int, n_tool: int):
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n_user):
        msgs.append({"role": "user", "content": f"u{i}"})
        msgs.append({"role": "assistant", "content": f"a{i}"})
    for j in range(n_tool):
        msgs.append({"role": "tool", "tool_call_id": f"t{j}", "content": "res"})
    out = _direct_messages_for_pre_compress_memory(msgs)
    assert all(m["role"] in {"user", "assistant"} for m in out)
    assert len(out) == 2 * n_user


@given(msg=st.text(min_size=1, max_size=80))
def test_emit_feasibility_notice_dedupes_identical_messages(msg: str):
    emitted: list[str] = []
    agent = SimpleNamespace(_emit_warning=emitted.append, _last_feasibility_notice=None)
    _emit_feasibility_notice(agent, msg)
    _emit_feasibility_notice(agent, msg)
    assert emitted == [msg]


@given(
    user_text=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ", min_size=1, max_size=80).filter(str.strip),
)
def test_ensure_compressed_has_user_turn_inserts_or_preserves_anchor(user_text: str):
    orig = [{"role": "user", "content": user_text}, {"role": "assistant", "content": "ok"}]
    compressed = [{"role": "assistant", "content": "summary"}]
    outcome = _ensure_compressed_has_user_turn(orig, compressed)
    assert outcome in {"inserted", "merged"}
    assert any(_is_real_user_message(m) for m in compressed)
    assert _ensure_compressed_has_user_turn(orig, compressed) == "already_present"


def test_lcm_summary_carrier_does_not_count_as_the_user_turn():
    prompt = "ota must handle release and dev builds"
    original = [
        {"role": "user", "content": "older task"},
        {"role": "assistant", "content": "did it"},
        {"role": "user", "content": prompt},
    ]
    carriers = [
        "[Session Arc Summary (d1, node 80)]\n1. Current focus: revert the spec",
        "[Recent Summary (d0, node 1)]\nrecent",
        "[Durable Summary (d2, node 3)]\ndurable",
        "[Depth-3 Summary (d3, node 4)]\ndeeper",
        "[Current user objective preserved from compacted history]\nkeep",
        "The only task is the user message after this summary. "
        "If no user message appears after this summary, do nothing.\n\n"
        "[Session Arc Summary (d1, node 80)]\nbody",
    ]
    for content in carriers:
        compressed = [{"role": "user", "content": content}]
        assert _is_real_user_message(compressed[0]) is False
        outcome = _ensure_compressed_has_user_turn(original, compressed)
        assert outcome == "inserted"
        assert compressed[-1]["content"] == prompt
        assert compressed[0]["content"] == content


@given(
    skills=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=20),
        min_size=1,
        max_size=5,
        unique=True,
    )
)
def test_pruned_skill_reload_notice_lists_every_pruned_skill(skills: list[str]):
    from agent.compaction.stubs import _skill_pruned_marker

    msgs = [{"role": "user", "content": "\n".join(_skill_pruned_marker(s) for s in skills)}]
    notice = _pruned_skill_reload_notice(msgs)
    for s in skills:
        assert s in notice


@given(in_place=st.booleans())
def test_conversation_history_after_compression_respects_in_place_flag(in_place: bool):
    agent = SimpleNamespace(_last_compaction_in_place=in_place)
    msgs = [{"role": "user", "content": "hi"}]
    out = conversation_history_after_compression(agent, msgs)
    if in_place:
        assert out == msgs
        assert out is not msgs
    else:
        assert out is None


def test_snapshot_compressor_attempt_state_returns_dict():
    comp = SimpleNamespace(compression_count=3)
    snap = _snapshot_compressor_attempt_state(comp)
    assert isinstance(snap, dict)


def test_stamp_scoped_twins_is_safe_on_empty_lists():
    assert _stamp_scoped_twins([], {}) is None
