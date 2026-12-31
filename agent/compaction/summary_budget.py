"""Window-scaled summarizer input caps and conservative token estimation.

Pure stdlib helpers shared by ``SummaryInputSamplingMixin``, ``ContextCompressor``, and
``SummaryGenerationMixin``. Keeping them in a small standalone module avoids growing
``context_compressor.py`` past its size ratchet and keeps every bound unit-testable without mocks.
"""

from __future__ import annotations

import contextlib
import contextvars
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

# Baseline defaults matching historical ContextCompressor constants (safe for <= 200K windows and unknown windows).
SUMMARY_INPUT_MAX_CHARS_DEFAULT = 160_000
SUMMARY_SCALE_BASE_CONTEXT = 200_000
SUMMARY_SCALE_MAX = 4.0  # up to 640K chars / 24K per-message / 6K tool-args at >= 800K windows
# Cost/latency ceiling (measured in rough tokens): covers large real-world folds while bounding latency
# (600s compaction timeout), spend, and 200K tiers. Skipped when _SUMMARY_INPUT_MAX_CHARS is overridden.
SUMMARY_INPUT_MAX_TOKENS = 200_000

CONTENT_MAX_DEFAULT = 6000
CONTENT_HEAD_DEFAULT = 4000
CONTENT_TAIL_DEFAULT = 1500
TOOL_ARGS_MAX_DEFAULT = 1500
TOOL_ARGS_HEAD_DEFAULT = 1200

OUTPUT_RESERVE_MIN_FRACTION = 0.10
OUTPUT_RESERVE_BUDGET_MULTIPLE = 2

# Per-request active character cap carried via ContextVar so existing subclass overrides of
# _serialize_records_for_summary / _serialize_for_summary / _render_tool_args_for_summary /
# _turns_input_cap / _bounded_previous_summary keep their exact historical signatures.
_ACTIVE_SUMMARY_CAP: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "hermes_active_summary_input_cap", default=None,
)


@dataclass(frozen=True, slots=True)
class SummaryRetryContext:
    """Per-attempt retry state carried via ContextVar so ``_on_summary_failure`` keeps its historical signature."""

    messages: Sequence[Mapping[str, Any]]
    input_cap: int
    retried: bool
    summary_budget: int


_ACTIVE_RETRY_CTX: contextvars.ContextVar[Optional[SummaryRetryContext]] = contextvars.ContextVar(
    "hermes_active_summary_retry_ctx", default=None,
)

# Prebuilt C-level translation tables for fast O(N) conservative token estimation.
_STRIP_DIGITS = str.maketrans("", "", "0123456789")
_STRIP_PUNCT = str.maketrans("", "", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_STRIP_ALPHA = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_STRIP_HEX = str.maketrans("", "", "0123456789abcdefABCDEF")
# Linear O(N) scan with zero backtracking: inspects contiguous alphanumeric runs >= 12 chars.
_ALNUM_RUN_RE = re.compile(r"[A-Za-z0-9]{12,}")


@contextlib.contextmanager
def active_summary_input_cap(max_chars: Optional[int]) -> Iterator[None]:
    """Bind the active summary input char cap for the current request build (re-entrant & thread-safe)."""
    token = _ACTIVE_SUMMARY_CAP.set(max_chars)
    try:
        yield
    finally:
        _ACTIVE_SUMMARY_CAP.reset(token)


def current_summary_input_cap() -> Optional[int]:
    """The active summary input char cap bound by ``_fit_summary_request``, or None outside a build."""
    return _ACTIVE_SUMMARY_CAP.get()


@contextlib.contextmanager
def active_summary_retry_context(
    messages: Sequence[Mapping[str, Any]], input_cap: int, *, retried: bool, summary_budget: int,
) -> Iterator[None]:
    """Bind retry state around ``_on_summary_failure`` without changing its subclass-facing signature."""
    token = _ACTIVE_RETRY_CTX.set(SummaryRetryContext(messages, input_cap, retried, summary_budget))
    try:
        yield
    finally:
        _ACTIVE_RETRY_CTX.reset(token)


def current_summary_retry_context() -> Optional[SummaryRetryContext]:
    """The active retry state bound around ``_on_summary_failure``, or None if called directly."""
    return _ACTIVE_RETRY_CTX.get()


@dataclass(frozen=True, slots=True)
class SummaryMessageCaps:
    """Effective per-message serialization caps for a single summary request."""

    content_max: int
    content_head: int
    content_tail: int
    tool_args_max: int
    tool_args_head: int


def summary_window_scale(window_tokens: Optional[int]) -> float:
    """Scale factor for summarizer caps: 1.0 at <= 200K (or unknown), linear up to 4.0 at >= 800K."""
    if not window_tokens or window_tokens <= SUMMARY_SCALE_BASE_CONTEXT:
        return 1.0
    return min(window_tokens / SUMMARY_SCALE_BASE_CONTEXT, SUMMARY_SCALE_MAX)


def scaled_summary_input_cap(
    window_tokens: Optional[int],
    base_cap: int = SUMMARY_INPUT_MAX_CHARS_DEFAULT,
    *,
    explicit_override: bool = False,
) -> int:
    """Initial character cap for the summarizer input; explicit overrides win even when equal to 160,000."""
    if explicit_override or base_cap != SUMMARY_INPUT_MAX_CHARS_DEFAULT:
        return max(1, base_cap)
    return int(base_cap * summary_window_scale(window_tokens))


def compute_message_caps(
    window_tokens: Optional[int],
    *,
    max_chars: Optional[int] = None,
    content_max: int = CONTENT_MAX_DEFAULT,
    content_head: int = CONTENT_HEAD_DEFAULT,
    content_tail: int = CONTENT_TAIL_DEFAULT,
    tool_args_max: int = TOOL_ARGS_MAX_DEFAULT,
    tool_args_head: int = TOOL_ARGS_HEAD_DEFAULT,
) -> SummaryMessageCaps:
    """Per-message body and tool-arg caps scaled with ``window_tokens`` (clamped on smaller retries).

    Any group explicitly overridden away from the ``ContextCompressor`` defaults is preserved verbatim.
    """
    scale = summary_window_scale(window_tokens)
    if max_chars is not None and max_chars > 0:
        scale = max(1.0, min(scale, max_chars / SUMMARY_INPUT_MAX_CHARS_DEFAULT))

    if (content_max, content_head, content_tail) == (
        CONTENT_MAX_DEFAULT, CONTENT_HEAD_DEFAULT, CONTENT_TAIL_DEFAULT,
    ):
        c_max = int(CONTENT_MAX_DEFAULT * scale)
        c_head = int(CONTENT_HEAD_DEFAULT * scale)
        c_tail = int(CONTENT_TAIL_DEFAULT * scale)
    else:
        c_max, c_head, c_tail = content_max, content_head, content_tail

    if (tool_args_max, tool_args_head) == (TOOL_ARGS_MAX_DEFAULT, TOOL_ARGS_HEAD_DEFAULT):
        t_max = int(TOOL_ARGS_MAX_DEFAULT * scale)
        t_head = int(TOOL_ARGS_HEAD_DEFAULT * scale)
    else:
        t_max, t_head = tool_args_max, tool_args_head

    return SummaryMessageCaps(
        content_max=c_max,
        content_head=c_head,
        content_tail=c_tail,
        tool_args_max=t_max,
        tool_args_head=t_head,
    )


def estimate_summary_input_tokens(text: str) -> int:
    """Conservative token estimate for summary-window overflow protection.

    ``estimate_tokens_rough`` (chars/4 for ASCII) undercounts digits, hex, JSON, and opaque IDs by up
    to 4x on BPE tokenizers (e.g. 160K digits = 160K tokens on Qwen3.6/Gemma-4 vs 40K rough). This
    estimator errs high across prose, code, JSON, hex, digits, CJK, and emoji in O(N) time:

    - Non-ASCII chars: ``max(count, ceil(utf8_bytes / 3))`` (1 tok/CJK/Cyrillic char, 2 tok/emoji).
    - ASCII digits ``0-9``: 1 token per char.
    - ASCII punctuation/symbols: 0.5 token per char (conservative for JSON/code without over-cutting prose).
    - Alpha chars inside contiguous hex runs (>= 12 chars with a digit or >= 4 distinct hex chars) or
      digit-bearing opaque runs (>= 16 chars): 1 token per char.
    - Remaining ASCII letters and whitespace: ``ceil(chars / 3)`` (~1.2–1.35x English prose).
    """
    if not text:
        return 0
    if text.isascii():
        non_ascii_tokens = 0
        ascii_part = text
    else:
        ascii_part = text.encode("ascii", "ignore").decode("ascii")
        non_ascii_count = len(text) - len(ascii_part)
        non_ascii_bytes = len(text.encode("utf-8", "replace")) - len(ascii_part)
        non_ascii_tokens = max(non_ascii_count, (non_ascii_bytes + 2) // 3)

    if not ascii_part:
        return non_ascii_tokens

    digits = len(ascii_part) - len(ascii_part.translate(_STRIP_DIGITS))
    punct = len(ascii_part) - len(ascii_part.translate(_STRIP_PUNCT))
    opaque_alpha = 0
    for match in _ALNUM_RUN_RE.finditer(ascii_part):
        run = match.group(0)
        has_digit = len(run.translate(_STRIP_DIGITS)) < len(run)
        is_hex = not run.translate(_STRIP_HEX) and (has_digit or len(set(run.lower())) >= 4)
        if is_hex or (len(run) >= 16 and has_digit):
            opaque_alpha += len(run) - len(run.translate(_STRIP_ALPHA))
    rest = max(0, len(ascii_part) - digits - punct - opaque_alpha)
    return non_ascii_tokens + digits + (punct + 1) // 2 + opaque_alpha + (rest + 2) // 3


def estimate_summary_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Conservative token estimate for an assembled OpenAI-shape summarizer request."""
    total = 0
    for msg in messages:
        total += 4  # per-message chat-template framing
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_summary_input_tokens(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    total += estimate_summary_input_tokens(part)
                elif isinstance(part, Mapping):
                    text = part.get("text")
                    if isinstance(text, str):
                        total += estimate_summary_input_tokens(text)
        for tc in msg.get("tool_calls") or ():
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            if not isinstance(fn, Mapping):
                continue
            total += 4
            name = fn.get("name")
            if isinstance(name, str):
                total += estimate_summary_input_tokens(name)
            arguments = fn.get("arguments")
            if isinstance(arguments, str):
                total += estimate_summary_input_tokens(arguments)
    return total


def summary_input_token_limit(window_tokens: int, summary_budget_tokens: int) -> int:
    """Window-safety token budget for a summary request (window minus output/reasoning reserve)."""
    output_reserve = max(
        max(0, summary_budget_tokens) * OUTPUT_RESERVE_BUDGET_MULTIPLE,
        int(window_tokens * OUTPUT_RESERVE_MIN_FRACTION),
    )
    return max(1, window_tokens - output_reserve)
