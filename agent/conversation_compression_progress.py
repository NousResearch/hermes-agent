"""Live narration for a streaming context compression.

Compression is ONE auxiliary LLM call, so a phase that lasts minutes has no step count to report.
The only forward measure it has is the summary text itself: what the summarizer has streamed
against the output size its prompt asked for. This module owns that projection and the status line
it publishes, so the compaction host stays a host and the projector can be tested on its own.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from agent.context_engine import CompactionProgressText

logger = logging.getLogger(__name__)

# Never claim completion before the commit does: a model that overshoots its target would otherwise
# sit at 100% while the compacted transcript was still being written.
PERCENT_CAP = 95.0


def summary_output_target(tail_mode: str, summary_budget: int, session_log_tokens: int) -> int:
    """The output size the summarizer is asked for, in tokens — the denominator of the percent.

    Mirrors the prompt's own "Target ~N tokens" line, session-log section included, so a client
    shows the number the model was given rather than a second guess.
    """
    return max(1, int(summary_budget) + (session_log_tokens if tail_mode == "lean" else 0))


def summary_progress(compressor: Any) -> Optional[tuple[int, int]]:
    """``(tokens streamed, target tokens)`` for the summary in flight, or ``None``.

    Read from inside the aux progress hook, which fires on the thread that consumes the stream
    (``agent.auxiliary_client.aux_progress_chars``). Chars→tokens is the repo's rough 4:1 estimate,
    the same unit the prompt's own budget is written in.
    """
    target = getattr(compressor, "_summary_progress_target_tokens", 0) or 0
    if target <= 0:
        return None
    from agent.auxiliary_client import aux_progress_chars
    chars = aux_progress_chars()
    return ((chars + 3) // 4, target)


class CompressionProgressNarration:
    """Narrate how far the streaming summary has got, on the compaction status line.

    Installed as the aux progress hook, this keeps the commit fence alive (the hook's original job)
    and, at most once a second, republishes the compaction status carrying the fraction — so a
    multi-minute /compress reads as progress instead of a hang (#147491).

    The percent never exceeds 95%, never decreases when a retry restarts the stream, and is absent
    (never zero) before the first token: an unknown fraction must not render as a full bar.
    """

    _EMIT_INTERVAL_SECONDS = 1.0

    def __init__(self, agent: Any, fence: Optional[Any], *, enabled: bool) -> None:
        # ``fence`` is a ``CompressionCommitFence``; typed loosely so this module never imports the
        # host that installs it (the host imports this one).
        self._agent, self._fence, self._enabled = agent, fence, enabled
        self._last_emit = 0.0
        self._last_percent = -1.0

    def tick(self) -> None:
        """Aux progress hook: fired per streamed chunk. Never raises (the stream calls it hot)."""
        if self._fence is not None:
            self._fence.touch_progress()
        if not self._enabled:
            return
        now = time.monotonic()
        if now - self._last_emit < self._EMIT_INTERVAL_SECONDS:
            return
        line = self._line()
        if line is None:
            return
        self._last_emit = now
        emit = getattr(self._agent, "_emit_status", None)
        if not callable(emit):
            return
        try:
            emit(line)
        except Exception:
            logger.debug("status emit error in compression progress", exc_info=True)

    def _line(self) -> Optional[CompactionProgressText]:
        current = summary_progress(getattr(self._agent, "context_compressor", None))
        if not current:
            return None
        tokens, target = current
        percent = min(PERCENT_CAP, tokens * 100 / target)
        if percent <= self._last_percent:
            return None
        self._last_percent = percent
        return CompactionProgressText(
            f"🗜️ Compression Context — summarizing… {percent:.2f}% ({tokens:,}/{target:,} tok)"
        )
