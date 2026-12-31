"""The prepared-summary would-grow check sizes the window on the unpruned transcript (``compression.prepare_ahead``).

``compress()`` plans on a pruned copy where old tool results are short stubs, but the commit guard
(``conversation_compression._guard_compressed_growth``) compares the result with the UNPRUNED transcript. Sizing
``_no_shrink`` on the pruned stubs refused a prepared summary the commit would accept, and the compaction paid a
second, inline summary for the same window. The check now measures the canonical rows the summary replaces.
"""
from __future__ import annotations

import threading
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from agent.compaction.modes import prepared as pc
from agent.model_metadata import estimate_messages_tokens_rough
from tests.agent.test_prepared_compaction import _StubCompressor, _agent, _compressor


def _transcript(rounds: int, size: int = 12_000) -> list[dict]:
    """Tool rounds whose ~12k-char results the pre-summary prune turns into short stubs."""
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(rounds):
        cid = f"call_{i}"
        msgs += [
            {"role": "user", "content": f"u{i} please run step {i}"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": f'{{"command": "s{i}"}}'}}]},
            {"role": "tool", "tool_call_id": cid, "content": f"out{i} " + f"{i:04d}-line " * (size // 10)},
            {"role": "assistant", "content": f"done step {i}"},
        ]
    return msgs


def _run(monkeypatch, ratio: float) -> tuple[Any, list[dict], list[dict], list[tuple[str, object]]]:
    """Compact a transcript whose background pass summarises to *ratio* times the ORIGINAL rows it read."""
    generate = _StubCompressor._generate_summary

    def sized(self, turns_to_summarize, focus_topic=None, memory_context="", bypass_cooldown=False):
        base = generate(self, turns_to_summarize, focus_topic, memory_context, bypass_cooldown)
        if threading.current_thread().name != "compaction-prepare":
            return base
        chars = int(estimate_messages_tokens_rough(turns_to_summarize) * 4 * ratio)
        return self._with_summary_prefix("PREPARED " + "w" * chars)

    monkeypatch.setattr(_StubCompressor, "_generate_summary", sized)
    events: list[tuple[str, object]] = []
    record = pc._record

    def recording(event: str, **dims: Any) -> None:
        events.append((event, dims.get("reason")))
        record(event, **dims)

    monkeypatch.setattr(pc, "_record", recording)
    cc, msgs = _compressor(), _transcript(12)
    plan, pruned, start, end = cc._plan_compaction_window(msgs)
    # The premise: the pruned window is tiny next to its originals, so a mid-sized summary sits between them.
    assert pruned and estimate_messages_tokens_rough(plan[start:end]) * 4 < estimate_messages_tokens_rough(msgs[start:end])
    thread = pc.maybe_prepare(_agent(cc), msgs, origin="tool-batch")
    assert thread is not None
    thread.join(5.0)
    compressed = cc.compress(msgs, current_tokens=cc.threshold_tokens + 1)
    return cc, msgs, compressed, events


def test_a_prepared_summary_over_pruned_tool_results_splices_without_an_inline_summary(monkeypatch):
    cc, msgs, compressed, events = _run(monkeypatch, 0.5)
    summaries = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summaries) == 1 and "PREPARED" in summaries[0]
    assert [call["worker"] for call in cc.calls] == [True]  # one summary call: the pass's, none inline
    assert ("discarded", "would_grow") not in events
    # The commit guard's baseline: the result is smaller than the unpruned transcript it replaces.
    assert estimate_messages_tokens_rough(compressed) < estimate_messages_tokens_rough(msgs)


def test_a_prepared_summary_larger_than_the_unpruned_originals_is_still_refused(monkeypatch):
    cc, _msgs, compressed, events = _run(monkeypatch, 1.5)
    summaries = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summaries) == 1 and "PREPARED" not in summaries[0]  # summarised inline instead
    assert [call["worker"] for call in cc.calls] == [True, False]
    assert ("discarded", "would_grow") in events


_ROW = st.builds(lambda role, n: {"role": role, "content": "c" * n}, st.sampled_from(["user", "assistant"]),
                 st.integers(0, 4000))


@settings(max_examples=200, deadline=None)
@given(
    canonical=st.lists(_ROW, min_size=2, max_size=12),
    data=st.data(),
)
def test_no_shrink_measures_the_canonical_window_when_index_aligned(canonical, data):
    """``_no_shrink`` refuses exactly when the summary is not smaller than the CANONICAL window (the commit's
    baseline), whatever the pruned plan holds; without an aligned canonical copy it falls back to the plan."""
    end = data.draw(st.integers(1, len(canonical)), label="end")
    start = data.draw(st.integers(0, end - 1), label="start")
    plan = [dict(row, content=row["content"][: data.draw(st.integers(0, len(row["content"])))]) for row in canonical]
    summary = "s" * data.draw(st.integers(0, 20_000), label="summary_chars")
    entry = pc.PreparedSummary("S", start, end, (), summary, summary)
    size = estimate_messages_tokens_rough([{"role": "user", "content": summary}])

    def refused(rows: list[dict]) -> bool:
        return size >= estimate_messages_tokens_rough(rows[start:end])

    verdict = pc._no_shrink(entry, plan, start, canonical)
    assert (verdict is not None) == refused(canonical)
    assert verdict is None or verdict.code == "would_grow"
    assert (pc._no_shrink(entry, plan, start) is not None) == refused(plan)
    misaligned = canonical + [{"role": "user", "content": "x"}]
    assert (pc._no_shrink(entry, plan, start, misaligned) is not None) == refused(plan)
    # Pruning only shortens rows, so the canonical baseline never refuses what the pruned baseline accepts.
    if not refused(plan):
        assert not refused(canonical)
