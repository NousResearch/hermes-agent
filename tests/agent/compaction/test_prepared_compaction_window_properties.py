"""Property tests: the prepared-summary planners accept a transcript of any length.

``compress()`` refuses a transcript no longer than its protected head before it plans a window, but
``PreparedCompaction`` plans on every transcript it sees (``maybe_prepare`` and the held-candidate check
after a rewind). These drive the real compressor and the real holder, without mocks, across short
transcripts and protection settings larger than the transcript.
"""

from __future__ import annotations

from typing import Any

from hypothesis import HealthCheck, given, settings, strategies as st

from agent.compaction.modes.prepared import PreparedCompaction, PreparedSummary
from agent.compaction.context_compressor import ContextCompressor

SETTINGS = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_SESSION = "S1"


@st.composite
def transcripts(draw: st.DrawFn) -> list[dict[str, Any]]:
    n = draw(st.integers(min_value=0, max_value=30))
    rows: list[dict[str, Any]] = []
    if n and draw(st.booleans()):
        rows.append({"role": "system", "content": "You are a test agent."})
    while len(rows) < n:
        role = "user" if not rows or rows[-1]["role"] != "user" else "assistant"
        rows.append({"role": role, "content": f"{role} {len(rows)} " + "z" * draw(st.integers(0, 400))})
    return rows


@st.composite
def compressors(draw: st.DrawFn) -> ContextCompressor:
    c = ContextCompressor(
        model="test/model", threshold_percent=0.85, protect_first_n=draw(st.integers(0, 20)),
        protect_last_n=draw(st.integers(0, 20)), quiet_mode=True, config_context_length=4_000,
    )
    c.tail_token_budget = draw(st.integers(min_value=0, max_value=1_200))
    c._session_id = _SESSION
    return c


@SETTINGS
@given(messages=transcripts(), c=compressors())
def test_planned_window_is_in_range_for_any_transcript_length(messages, c):
    working, _pruned, start, end = c._plan_compaction_window(messages)
    assert 0 <= start <= len(working)
    assert 0 <= end <= len(working)
    if c._protect_head_size(working) >= len(working):
        assert start >= end  # nothing to summarise: the head covers the transcript


@SETTINGS
@given(messages=transcripts(), c=compressors(), start=st.integers(0, 30), width=st.integers(0, 30))
def test_check_held_never_raises_and_keeps_only_a_matching_candidate(messages, c, start, width):
    holder = PreparedCompaction()
    end = start + width
    held = PreparedSummary(
        session_id=_SESSION, compress_start=start, compress_end=end,
        identities=tuple(("user", None, "") for _ in range(end)), summary="summary", body="body",
    )
    holder._entry = held
    holder._check_held(c, messages)
    assert holder._unchecked is False
    if end > len(messages):
        assert holder._entry is None  # a window past the transcript cannot splice
