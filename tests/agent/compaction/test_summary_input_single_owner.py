"""The sampler is the single owner of summarizer-input bounding.

``_serialize_records_for_summary`` must hand records over whole: a per-record cut there dropped the
middle of every large tool result even when the whole transcript fit the summarizer's input cap, so a
fact at the midpoint of a 12k tool output never reached the summary model. ``_sample_summary_records``
keeps records whole under the cap and, over it, bounds them with a marked middle cut.

No mocks: a real ``ContextCompressor`` serializes, the real sampler bounds, and the real
``typed_summary_messages`` builds the request rows, in the order ``_generate_summary`` runs them.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.stubs import _ELISION_MARKER_TEMPLATE, elide_middle
from agent.compaction.summary_input import (
    _RECORD_SEPARATOR,
    SampledSlice,
    SummaryInputSamplingMixin,
    _fair_record_limit,
    typed_summary_messages,
)

SETTINGS = settings(max_examples=60, deadline=None)

_ELISION_PREFIX = _ELISION_MARKER_TEMPLATE.split("{", 1)[0]
_FILLER = "filler words keep the tool output long enough. "


def _compressor(tail_mode: str = "lean") -> ContextCompressor:
    return ContextCompressor(model="test/model", base_url="http://127.0.0.1:9", api_key="sk-fake-test",
                             provider="custom", quiet_mode=True, config_context_length=200_000,
                             protect_first_n=2, protect_last_n=4, tail_mode=tail_mode)


def _fact(i: int) -> str:
    return f"PLANTEDFACT{i:02d}QZ"


def _body(i: int, size: int, at: int) -> str:
    """A ``size``-char tool output with ``_fact(i)`` starting near char ``at``."""
    fact = _fact(i)
    pad = (_FILLER * (size // len(_FILLER) + 2))
    at = max(0, min(at, size - len(fact)))
    return pad[:at] + fact + pad[: size - at - len(fact)]


def _transcript(sizes: list[int], positions: list[int]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = [{"role": "user", "content": "read every log and remember the facts"}]
    for i, (size, at) in enumerate(zip(sizes, positions)):
        cid = f"call_{i}"
        turns.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"log{i}.txt"})}}]})
        turns.append({"role": "tool", "tool_call_id": cid, "name": "read_file", "content": _body(i, size, at)})
    return turns


def _summary_input(compressor: ContextCompressor, turns: list[dict[str, Any]]):
    """Serialize, bound and type ``turns`` exactly as ``_generate_summary`` does."""
    records = compressor._serialize_records_for_summary(turns)
    slices: list[SampledSlice] = []
    text, coverage = compressor._sample_summary_records(
        records, slices, max_chars=compressor._turns_input_cap(), max_slices=None if compressor.tail_mode == "lean" else 2)
    typed = typed_summary_messages(turns, records, slices, lambda m: m.get("role") == "user",
                                   compressor._render_tool_args_for_summary)
    return records, slices, text, coverage, typed


def _typed_text(typed: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content") or "") for m in typed)


def _sent_chars(typed: list[dict[str, Any]]) -> int:
    return sum(len(m.get("content") or "") + sum(len(tc["function"]["arguments"]) for tc in m.get("tool_calls") or ())
               for m in typed)


@pytest.mark.parametrize("tail_mode", ["lean", "legacy"])
def test_twelve_midpoint_facts_survive_large_tool_outputs(tail_mode: str) -> None:
    compressor = _compressor(tail_mode)
    turns = _transcript([12_000] * 12, [6_000] * 12)
    _records, _slices, text, coverage, typed = _summary_input(compressor, turns)

    assert len(text) <= compressor._turns_input_cap(), "setup: the transcript must fit the input cap"
    serialized = compressor._serialize_for_summary(turns)
    typed_text = _typed_text(typed)
    assert sum(_fact(i) in serialized for i in range(12)) == 12
    assert sum(_fact(i) in typed_text for i in range(12)) == 12
    # Under the cap nothing is cut anywhere: no record-level or intra-record elision.
    assert coverage["omitted_chars"] == 0 and coverage["elided_record_count"] == 0
    assert _ELISION_PREFIX not in serialized and _ELISION_PREFIX not in typed_text
    for turn in turns[2::2]:
        assert turn["content"] in typed_text


@SETTINGS
@given(data=st.data(), count=st.integers(1, 14))
def test_under_cap_records_reach_the_summarizer_whole(data: st.DataObject, count: int) -> None:
    compressor = _compressor()
    cap = compressor._turns_input_cap()
    # Each record may be far over the legacy 6k per-record cut; together they still fit the input cap.
    per_record = (cap - 4_000) // count
    sizes = data.draw(st.lists(st.integers(200, min(per_record, 30_000)), min_size=count, max_size=count))
    positions = [data.draw(st.integers(0, size)) for size in sizes]
    turns = _transcript(sizes, positions)

    _records, _slices, text, coverage, typed = _summary_input(compressor, turns)

    assert len(text) <= cap
    assert coverage["omitted_chars"] == 0 and coverage["elided_record_count"] == 0
    typed_text = _typed_text(typed)
    assert all(_fact(i) in text and _fact(i) in typed_text for i in range(count))
    assert all(turn["content"] in typed_text for turn in turns[2::2])


@SETTINGS
@given(data=st.data(), count=st.integers(2, 14), cap=st.integers(3_000, 40_000))
def test_over_cap_input_stays_bounded_with_marked_cuts(data: st.DataObject, count: int, cap: int) -> None:
    compressor = _compressor()
    compressor._SUMMARY_INPUT_MAX_CHARS = cap
    sizes = data.draw(st.lists(st.integers(cap // count + 500, 3 * cap), min_size=count, max_size=count))
    turns = _transcript(sizes, [s // 2 for s in sizes])

    records, slices, text, coverage, typed = _summary_input(compressor, turns)

    assert sum(len(r) for r in records) > cap, "setup: input must exceed the cap"
    assert len(text) <= compressor._turns_input_cap() <= cap
    assert _sent_chars(typed) <= cap
    assert coverage["omitted_chars"] > 0
    # Every record the sampler shortened carries the explicit intra-record elision marker.
    for start, shown in slices:
        for offset, display in enumerate(shown):
            original = records[start + offset]
            if display != original:
                assert len(display) < len(original) and _ELISION_PREFIX in display
                assert display in text
    # Every dropped run of records is named by a records-elided marker.
    if coverage["elided_record_count"]:
        assert "chars elided" in text and "chars elided" in _typed_text(typed)


# ---------------------------------------------------------------------------
# Over the cap the sampler shrinks before it drops
# ---------------------------------------------------------------------------


@SETTINGS
@given(lengths=st.lists(st.integers(0, 50_000), min_size=1, max_size=40), budget=st.integers(0, 400_000))
def test_fair_record_limit_is_the_largest_limit_that_fits(lengths: list[int], budget: int) -> None:
    limit = _fair_record_limit(lengths, budget)
    assert sum(min(n, limit) for n in lengths) <= budget
    if limit < max(lengths):
        assert sum(min(n, limit + 1) for n in lengths) > budget


def _old_serializer_cut(record: str) -> str:
    """The per-record cut the serializer used to apply before the sampler saw a record."""
    return elide_middle(record, 4000, 1500) if len(record) > 6000 else record


@SETTINGS
@given(sizes=st.lists(st.integers(0, 40_000), min_size=1, max_size=40), cap=st.integers(20_000, 200_000),
       max_slices=st.sampled_from([None, 2]))
def test_sampler_keeps_every_record_whenever_the_old_per_record_cut_fit(
    sizes: list[int], cap: int, max_slices: int | None,
) -> None:
    records = [f"R{i:02d}|" + "w" * size for i, size in enumerate(sizes)]
    sampler = type("Sampler", (SummaryInputSamplingMixin,), {"_SUMMARY_INPUT_MAX_CHARS": cap})
    runs: list[SampledSlice] = []
    text, coverage = sampler._sample_summary_records(records, runs, max_slices=max_slices)

    assert len(text) <= cap
    if len(_RECORD_SEPARATOR.join(map(_old_serializer_cut, records))) <= cap:
        # Never worse than the old cut: every record reaches the summarizer, its head included.
        assert coverage["elided_record_count"] == 0
        assert runs and runs[0][0] == 0 and len(runs[0][1]) == len(records)
        assert all(f"R{i:02d}|" in text for i in range(len(records)))
    for start, shown in runs:
        for offset, display in enumerate(shown):
            original = records[start + offset]
            assert display == original or (len(display) < len(original) and _ELISION_PREFIX in display)
