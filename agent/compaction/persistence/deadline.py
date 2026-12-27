"""Compression time limits: the configured idle and total limits, and the fence deadline shared live
with the summary stream (sibling of ``conversation_compression``).

Compression waits a total time limit for its summary. That limit stops a summary that trickles
out a token at a time; on a laptop GPU, reading a 150K-token conversation alone can take longer
than the whole limit. Time llama-server spends reading the prompt therefore pushes the fence
deadline back (``CompressionCommitFence.extend_deadline``), and hosts read the deadline from the
fence instead of adding the configured limit to the time they started waiting.
"""

from __future__ import annotations

import contextlib
import math
import sys
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Callable, Optional

from agent import sleep_clock
from agent.proxy_bypass import is_loopback_host, split_host_port

if TYPE_CHECKING:
    from agent.compaction.persistence.fence import CompressionCommitFence

# Defaults for the in-agent progress-aware wrap; mirror hermes_cli.config.DEFAULT_CONFIG["compression"] keys.
DEFAULT_CONTEXT_TIMEOUT_SECONDS = 120.0
DEFAULT_CONTEXT_TOTAL_CEILING_SECONDS = 600.0


def resolve_context_compression_timeouts(compression_cfg: Optional[dict] = None) -> tuple[float, float]:
    """Return ``(idle_timeout_seconds, total_ceiling_seconds)``.
    ``idle_timeout_seconds <= 0`` disables the progress-aware wrapper. The ceiling is clamped to at least one
    idle window when the idle budget is positive."""
    idle = DEFAULT_CONTEXT_TIMEOUT_SECONDS
    ceiling = DEFAULT_CONTEXT_TOTAL_CEILING_SECONDS
    cfg = compression_cfg
    if cfg is None:
        cfg = {}
        with contextlib.suppress(Exception):
            from hermes_cli.config import load_config
            raw = load_config()
            maybe = raw.get("compression", {}) if isinstance(raw, dict) else {}
            cfg = maybe if isinstance(maybe, dict) else {}
    if isinstance(cfg, dict):
        # Explicit 0/negative idle disables; a non-positive ceiling is ignored.
        with contextlib.suppress(TypeError, ValueError):
            if cfg.get("context_timeout_seconds") is not None:
                idle = float(cfg["context_timeout_seconds"])
        with contextlib.suppress(TypeError, ValueError):
            if cfg.get("context_total_ceiling_seconds") is not None and float(cfg["context_total_ceiling_seconds"]) > 0:
                ceiling = float(cfg["context_total_ceiling_seconds"])
    if idle > 0:
        ceiling = max(ceiling, idle)
        # #114594: the aux summary attempt legitimately needs up to its own budget (floor 300s), while the
        # host idle watchdog defaults to 120s. Clamp the idle window up to at least the effective aux
        # compression timeout so prep/chunking work with no streamed tokens yet is not cut off. Only raises:
        # an explicit cfg value above the aux budget is kept, and idle never exceeds the ceiling.
        from agent.auxiliary_client import _effective_aux_timeout
        _aux_budget = float(_effective_aux_timeout("compression", None))
        if _aux_budget > 0:
            ceiling = max(ceiling, _aux_budget)
            idle = max(idle, min(_aux_budget, ceiling))
    return idle, ceiling


def _prior_timeout_failures(agent: Any) -> int:
    """Timeout-class failures this session that no healthy summary has cleared yet (type-pinned)."""
    count = getattr(getattr(agent, "context_compressor", None), "_consecutive_timeout_failures", 0)
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def request_exceeds_model_window(agent: Any, request_tokens: Any) -> Optional[bool]:
    """Whether a ~``request_tokens`` request cannot be sent at all (above the model's context window).
    ``None`` when either side is unknown (no compressor / unresolvable window / no estimate), so callers
    keep their conservative default instead of treating "unknown" as "fits"."""
    window = getattr(getattr(agent, "context_compressor", None), "context_length", None)
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return None
    if isinstance(request_tokens, bool) or not isinstance(request_tokens, int):
        return None
    return request_tokens > window


def configured_output_reserve(agent: Any) -> int:
    """Output tokens the agent's configured cap reserves in the window (``0`` when uncapped)."""
    raw_max = agent.max_tokens
    if not isinstance(raw_max, int) or isinstance(raw_max, bool) or raw_max <= 0:
        return 0
    return raw_max


def request_fits_with_output_reserve(agent: Any, request_tokens: Any) -> bool:
    """Whether a ~``request_tokens`` request plus the configured output cap fits the model window.
    The admission test for sending without an elective compaction; unknown or negative is not a fit."""
    if isinstance(request_tokens, bool) or not isinstance(request_tokens, int) or request_tokens < 0:
        return False
    return request_exceeds_model_window(agent, request_tokens + configured_output_reserve(agent)) is False


def resolve_context_compression_hard_ceiling(compression_cfg: Optional[dict] = None) -> float:
    """``compression.context_hard_ceiling_seconds``: an opt-in outer limit, counted from the moment
    compaction is requested, that prompt reading cannot push back. ``0`` (default) = off."""
    cfg = compression_cfg
    if cfg is None:
        cfg = {}
        with contextlib.suppress(Exception):
            from hermes_cli.config import load_config
            raw = load_config()
            maybe = raw.get("compression", {}) if isinstance(raw, dict) else {}
            cfg = maybe if isinstance(maybe, dict) else {}
    raw_val = cfg.get("context_hard_ceiling_seconds") if isinstance(cfg, dict) else None
    if isinstance(raw_val, bool):
        return 0.0
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        value = float(raw_val or 0)
        return value if math.isfinite(value) and value > 0 else 0.0
    return 0.0


def effective_ceiling(fence: CompressionCommitFence, ceiling: float, wait_started: float) -> float:
    """The total limit for a host that started waiting at *wait_started*: the configured
    *ceiling*, or longer once prompt reading pushed the fence deadline back."""
    deadline = fence.deadline_monotonic
    return ceiling if deadline is None else max(ceiling, deadline - wait_started)


class CompressionClock:
    """Keep absolute host deadlines monotonic, discounting sleep only during loopback calls."""

    def __init__(self, monotonic):
        self.monotonic = monotonic
        # Publish one snapshot to concurrent host polls, including during silent prefill.
        self._state: tuple[float, Callable[[], float] | None, float] = (0.0, None, 0.0)

    def credit(self) -> float:
        saved, sample, start = self._state
        if sample is None:
            return saved
        gap = sample() - start
        # Ignore sampling jitter between the two clock reads.
        return saved + (gap if gap >= 0.1 else 0.0)

    def local_call(self):
        return self._track(lambda: self.monotonic() - sleep_clock.awake_seconds())

    def share_with_waiter(self):
        """Follow this pass's live credit only from the moment the host joins."""
        waiter = _fence_clock.get()
        return waiter._track(self.credit) if waiter is not None else contextlib.nullcontext()

    @contextlib.contextmanager
    def _track(self, sample: Callable[[], float]):
        self._state = (self.credit(), sample, sample())
        try:
            yield
        finally:
            self._state = (self.credit(), None, 0.0)

    @contextlib.contextmanager
    def bind(self):
        token = _fence_clock.set(self)
        try:
            yield
        finally:
            _fence_clock.reset(token)


# The protected provider daemon inherits the caller's copied context.
# A process started before ``hermes update`` already loaded an old module path; reuse its
# ContextVar key so a prepared worker loaded afterward stays on the waiting host's clock.
_prior_deadline = (sys.modules.get("agent.compaction.conversation_compression_deadline")
                   or sys.modules.get("agent.conversation_compression_deadline"))
_prior_clock = _prior_deadline.__dict__.get("_fence_clock") if _prior_deadline is not None else None
_fence_clock: ContextVar[CompressionClock | None] = (
    _prior_clock if isinstance(_prior_clock, ContextVar)
    else ContextVar("compression_clock", default=None)
)


@contextlib.contextmanager
def compression_call_clock(base_url: str, task: str | None, monotonic):
    if task != "compression" or not is_loopback_host(split_host_port(base_url)[0]):
        yield monotonic
        return
    clock = _fence_clock.get() or CompressionClock(monotonic)
    with clock.local_call():
        yield sleep_clock.awake_seconds


@contextlib.contextmanager
def compression_deadline_scope(fence: Optional[CompressionCommitFence]):
    """Share *fence*'s deadline with the summary stream, live, and push it back while the
    server reads the prompt. A stream checks the deadline as it reads, so a later summary
    call in the same attempt sees the extended deadline too."""
    from agent.auxiliary_client import aux_stream_deadline
    from agent.local_prompt_progress import prompt_reading_hook

    if fence is None:
        yield
        return
    with (
        fence.clock.bind(), aux_stream_deadline(lambda: fence.deadline_monotonic),
        prompt_reading_hook(fence.extend_deadline),
    ):
        yield
