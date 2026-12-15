"""A streaming compression reports how far it has got, not just that it is alive.

Compression is ONE auxiliary LLM call, so there is no step count to divide: the only forward
measure is the summary text itself. ``_ChatStreamAccumulator`` already counts those characters for
the progress hook that keeps the commit fence alive (``touch_progress``); these tests pin the second
consumer of that same tick — the compaction status line a client shows as a percent.

The narration must stay honest: no number before the first token, never 100% before the commit
lands, never a number that goes backwards when a retry restarts the stream.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from agent.auxiliary_client import (
    _ChatStreamAccumulator,
    _notify_aux_dispatch,
    _notify_aux_progress,
    aux_progress_chars,
)
from agent.context_engine import CompactionProgressText
from agent.conversation_compression import CompressionCommitFence, is_compaction_progress_status
from agent.conversation_compression_progress import CompressionProgressNarration, summary_progress
# Imported at module scope: the gateway package runs its interrupted-update recovery on first
# import, which is home I/O the per-test guard refuses (correctly) to let a test trigger.
from gateway.run import _TELEGRAM_NOISY_STATUS_RE


def _chunk(text: str):
    """One streamed delta carrying ``text`` as assistant content."""
    delta = SimpleNamespace(content=text, reasoning=None, reasoning_content=None, tool_calls=None,
                            reasoning_details=None)
    return SimpleNamespace(id="c1", model="test/model", usage=None, choices=[SimpleNamespace(delta=delta)])


def _emitting_agent(tokens: int, target: int, *, target_visible: bool = True):
    """Agent double with a summary of ``tokens`` streamed against ``target``, and a status sink.

    The streamed length rides the real thread-local the aux client writes (``_notify_aux_progress``),
    so these tests exercise the projection the product uses rather than a stubbed tuple.
    """
    lines: list[str] = []
    compressor = SimpleNamespace(_summary_progress_target_tokens=target if target_visible else 0)

    if target_visible:
        _notify_aux_progress(tokens * 4)  # chars, at the repo's rough 4-chars-per-token estimate

    return SimpleNamespace(_emit_status=lines.append, context_compressor=compressor), lines


def test_streamed_summary_characters_become_the_reported_percent():
    """The percent a client shows is the summary text divided by the target the prompt asked for."""
    agent, lines = _emitting_agent(250, 1000)
    narration = CompressionProgressNarration(agent, None, enabled=True)

    narration.tick()

    assert len(lines) == 1
    line = lines[0]
    assert isinstance(line, CompactionProgressText), "a progress line must classify as compaction, not chatter"
    assert "25.00%" in line
    assert "250/1,000 tok" in line
    assert is_compaction_progress_status(line)


def test_percent_is_capped_and_never_runs_backwards():
    """A verbose model cannot claim completion, and a retry's reset stream cannot lower the number."""
    agent, lines = _emitting_agent(9_000, 1_000)
    narration = CompressionProgressNarration(agent, None, enabled=True)
    narration.tick()
    assert "95.00%" in lines[0]

    # The attempt restarts (fallback model): fewer streamed tokens than the last read.
    narration._last_emit = 0.0
    _notify_aux_progress(100 * 4)
    narration.tick()
    assert len(lines) == 1, "a lower read must not republish a smaller percent"


def test_narration_says_nothing_without_a_summary_in_flight_or_a_visible_phase():
    """Silence when there is no fraction to report, and when the phase was never announced."""
    quiet, quiet_lines = _emitting_agent(0, 1_000, target_visible=False)
    CompressionProgressNarration(quiet, None, enabled=True).tick()
    assert quiet_lines == []

    unseen, unseen_lines = _emitting_agent(250, 1000)
    CompressionProgressNarration(unseen, None, enabled=False).tick()
    assert unseen_lines == []


def test_the_hook_still_keeps_the_commit_fence_alive():
    """The narration replaced the bare fence hook, so it owns that job too (a stalled stream aborts)."""
    fence = CompressionCommitFence()
    assert fence.progress_observed is False

    agent, _ = _emitting_agent(250, 1000)
    CompressionProgressNarration(agent, fence, enabled=True).tick()

    assert fence.progress_observed is True


def test_accumulator_chars_are_what_the_compressor_divides():
    """End to end on the counting seam: streamed content chars → the compressor's (tokens, target)."""
    _notify_aux_dispatch()  # a fresh attempt starts the counter at zero
    assert aux_progress_chars() == 0

    accumulator = _ChatStreamAccumulator(model="test/model")
    for piece in ("## Summary\n", "Compressed ", "turns."):
        assert accumulator.feed(_chunk(piece)) is True

    chars = aux_progress_chars()
    assert chars == len("## Summary\nCompressed turns.")

    compressor = SimpleNamespace(_summary_progress_target_tokens=2)
    tokens, target = summary_progress(compressor)
    assert target == 2
    assert tokens == (chars + 3) // 4


def test_retry_dispatch_restarts_the_count():
    """A re-dispatched attempt must not inherit the previous attempt's streamed length."""
    _ChatStreamAccumulator(model="test/model").feed(_chunk("x" * 400))
    assert aux_progress_chars() == 400

    _notify_aux_dispatch()

    assert aux_progress_chars() == 0


def test_no_summary_in_flight_reports_no_progress():
    """Outside a summary call the compressor has nothing to be a fraction of."""
    assert summary_progress(SimpleNamespace(_summary_progress_target_tokens=0)) is None


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("🗜️ Compression Context — summarizing… 38.42% (3,048/8,000 tok)", "38.42%"),
    ],
)
def test_narrated_line_is_routine_compaction_chatter_for_chat_platforms(line, expected):
    """Gateways suppress routine compaction lines; the percent variant must match the same filter."""
    assert expected in line
    assert _TELEGRAM_NOISY_STATUS_RE.search(line), (
        "a per-second narration that escapes the gateway noise filter becomes an edit storm"
    )
    # Sanity: the pattern is a filter, not a wildcard that would swallow unrelated statuses.
    assert re.search(r"compression\s+context\s+[—-]\s+summarizing", line, re.IGNORECASE)
