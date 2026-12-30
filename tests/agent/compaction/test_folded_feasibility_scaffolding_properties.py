"""Hypothesis property tests for the feasibility latch (``agent.compaction._feasibility``) and the todo-snapshot
scaffolding helpers (``agent.compaction._scaffolding``), zero mocks: real helpers on real rows and real agents."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction._feasibility import (
    _direct_messages_for_pre_compress_memory,
    _emit_feasibility_notice,
    compression_route_identity,
    ensure_compression_feasibility_checked,
    lazy_compression_feasibility_check,
    revalidate_compression_feasibility,
)
from agent.compaction._scaffolding import (
    _SYNTHETIC_USER_FLAGS,
    _strip_stale_todo_snapshot,
    _todo_snapshot_is_only_content,
    close_todo_snapshot,
    is_user_role_scaffolding,
    without_merged_todo_snapshot,
)
from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY
from tools.todo_tool import TODO_INJECTION_FOOTER, TODO_INJECTION_HEADER

# User text that can never open a snapshot block or read as a timestamp/control frame.
_USER_TEXT = st.text(alphabet="abcxyz \n", max_size=40)
_WORDY = st.text(alphabet="abcxyz", min_size=1, max_size=20)
# Task lines may repeat the header or footer verbatim: ``close_todo_snapshot`` must keep the real end findable.
_TASK_LINE = st.one_of(st.text(alphabet="abc -[]x", max_size=20), st.just(TODO_INJECTION_FOOTER),
                       st.just(TODO_INJECTION_HEADER), st.just(""))
_SNAPSHOT = st.lists(_TASK_LINE, max_size=6).map(
    lambda lines: close_todo_snapshot("\n".join([TODO_INJECTION_HEADER, *lines])))


def _joined(*parts: str) -> str:
    return "\n\n".join(part for part in parts if part)


@given(head=_USER_TEXT, snapshot=_SNAPSHOT, tail=_USER_TEXT)
def test_strip_removes_exactly_the_closed_block_and_keeps_the_user_text(head, snapshot, tail):
    text = _joined(head, snapshot, tail)
    stripped = _strip_stale_todo_snapshot(text)
    assert stripped == _joined(head, tail)
    assert TODO_INJECTION_FOOTER not in stripped and TODO_INJECTION_HEADER not in stripped
    assert _strip_stale_todo_snapshot(stripped) == stripped  # one block: a second strip is a no-op


@given(head=_USER_TEXT, snapshot=_SNAPSHOT, tail=_USER_TEXT, image_url=_WORDY, other=_WORDY)
def test_structured_strip_keeps_every_non_snapshot_part_in_order(head, snapshot, tail, image_url, other):
    image = {"type": "image_url", "image_url": {"url": f"data:{image_url}"}}
    plain = {"type": "text", "text": other}
    content = [image, {"type": "text", "text": _joined(head, snapshot, tail)}, plain]
    stripped = _strip_stale_todo_snapshot(content)
    kept_text = _joined(head, tail)
    assert stripped == [image, *([{"type": "text", "text": kept_text}] if kept_text else []), plain]
    assert stripped[0] is image and stripped[-1] is plain


@given(snapshot=_SNAPSHOT, extra=_WORDY, structured=st.booleans())
def test_snapshot_only_rows_are_scaffolding_and_extra_text_is_not_only_content(snapshot, extra, structured):
    content = [{"type": "text", "text": snapshot}] if structured else snapshot
    assert _todo_snapshot_is_only_content(content, _strip_stale_todo_snapshot(content))
    assert is_user_role_scaffolding({"role": "user", "content": snapshot})
    with_text = _joined(snapshot, extra)
    content = [{"type": "text", "text": with_text}] if structured else with_text
    assert not _todo_snapshot_is_only_content(content, _strip_stale_todo_snapshot(content))


@given(text=_WORDY, flag=st.sampled_from(_SYNTHETIC_USER_FLAGS))
def test_producer_flags_mark_scaffolding_and_plain_typed_text_is_not(text, flag):
    assert is_user_role_scaffolding({"role": "user", "content": text, flag: True})
    assert not is_user_role_scaffolding({"role": "user", "content": text})


@given(head=_USER_TEXT, snapshot=_SNAPSHOT)
def test_rows_without_a_merge_prefix_read_unchanged(head, snapshot):
    row = {"role": "user", "content": _joined(head, snapshot)}
    assert without_merged_todo_snapshot(row) is row


_ROW = st.one_of(
    st.builds(lambda t: {"role": "user", "content": t}, _WORDY),
    st.builds(lambda t: {"role": "assistant", "content": t}, _WORDY),
    st.builds(lambda t: {"role": "assistant", "content": t, "tool_calls": [{"id": "c1"}]}, st.one_of(_WORDY, st.just(""))),
    st.builds(lambda t: {"role": "user", "content": t, COMPRESSED_SUMMARY_METADATA_KEY: True}, _WORDY),
    st.builds(lambda t: {"role": "tool", "tool_call_id": "c1", "content": t}, _WORDY),
    st.builds(lambda t: {"role": "system", "content": t}, _WORDY),
    st.just("not a row"),
)


@given(messages=st.lists(_ROW, max_size=12))
def test_pre_compress_memory_rows_are_direct_ordered_and_idempotent(messages):
    direct = _direct_messages_for_pre_compress_memory(messages)
    assert _direct_messages_for_pre_compress_memory(direct) == direct
    assert all(m["role"] in {"user", "assistant"} and "tool_calls" not in m for m in direct)
    assert not any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in direct)
    # Order-preserving: each kept row is a source row (minus tool_calls) and appears in source order.
    source = iter(m for m in messages if isinstance(m, dict))
    for kept in direct:
        assert any(kept == {k: v for k, v in m.items() if k != "tool_calls"} for m in source)
    expected = sum(1 for m in messages if isinstance(m, dict) and m["role"] in {"user", "assistant"}
                   and not m.get(COMPRESSED_SUMMARY_METADATA_KEY) and not (m.get("tool_calls") and not m["content"]))
    assert len(direct) == expected


@given(notices=st.lists(st.sampled_from(["clamped to 64k", "no aux provider", "provider unavailable"]), max_size=10))
def test_feasibility_notices_emit_once_per_change(notices):
    emitted: list[str] = []
    agent = SimpleNamespace(_emit_warning=emitted.append, _last_feasibility_notice=None)
    for notice in notices:
        _emit_feasibility_notice(agent, notice)
    assert emitted == [notice for notice, _ in itertools.groupby(notices)]
    if notices:
        assert agent._compression_warning == notices[-1]


def _agent(**extra):
    # compression disabled: the real probe returns at once, so the latch is exercised without a summariser.
    # The latch slots ``CompactionHostDefaults`` declares on the real agent.
    latch = {"_compression_feasibility_checked": False, "_compression_feasibility_route": None}
    return SimpleNamespace(compression_enabled=False, **{**latch, **extra})


@settings(max_examples=25, deadline=None)
@given(calls=st.integers(min_value=1, max_value=4))
def test_lazy_probe_latches_the_route_it_read_and_repeats_are_no_ops(calls):
    agent = _agent()
    for _ in range(calls):
        lazy_compression_feasibility_check(agent)
        assert agent._compression_feasibility_checked is True
        assert agent._compression_feasibility_route == compression_route_identity()


@settings(max_examples=25, deadline=None)
@given(tokens=st.integers(min_value=0, max_value=4 * MINIMUM_CONTEXT_LENGTH), has_compressor=st.booleans())
def test_deferred_probe_latches_only_from_the_smallest_summariser_window(tokens, has_compressor):
    agent = _agent(context_compressor=object() if has_compressor else None)
    ensure_compression_feasibility_checked(agent, tokens)
    latched = getattr(agent, "_compression_feasibility_checked", False)
    assert latched == (has_compressor and tokens >= MINIMUM_CONTEXT_LENGTH)
    if latched:
        assert agent._compression_feasibility_route == compression_route_identity()
        ensure_compression_feasibility_checked(agent, 0)  # a latched, unmoved route never re-probes or unlatches
        assert agent._compression_feasibility_checked is True


@settings(max_examples=25, deadline=None)
@given(has_compressor=st.booleans(), was_checked=st.booleans())
def test_revalidation_relatches_only_an_agent_with_a_compressor(has_compressor, was_checked):
    agent = _agent(context_compressor=object() if has_compressor else None,
                   _compression_feasibility_checked=was_checked)
    revalidate_compression_feasibility(agent)
    assert agent._compression_feasibility_checked is has_compressor
