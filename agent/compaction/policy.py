"""``compression.*`` and the context window parsed once into a frozen ``CompactionPolicy``; re-exports the
pure cut planner (``agent.compaction._cut_planner``) that turns a transcript snapshot plus that policy into a
``CutPlanFact``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
# Re-exported API; in-tree callers import agent.compaction._in_place directly (its docstring says why).
from agent.compaction._in_place import (
    IN_PLACE_DEPRECATION_WARNING,
    in_place_compaction,
)
# Re-exported API; in-tree callers import agent.compaction._tail_limits directly (its docstring says why).
from agent.compaction._tail_limits import (
    MAX_TAIL_MESSAGE_FLOOR,
    MIN_SUMMARY_TOKENS as _MIN_SUMMARY_TOKENS,
    TAIL_MAX_THRESHOLD_FRACTION,
    lean_trigger_limit,
    min_tail_rows,
    tail_soft_ceiling,
)
# Re-exported API; in-tree callers import agent.compaction._cut_planner directly (its docstring says why).
from agent.compaction._cut_planner import (
    ROW_OVERHEAD_TOKENS,
    CutPlanFact,
    plan_compaction_cut,
    plan_head_end,
)

FALLBACK_CONTEXT_LENGTH = 256_000  # when neither config nor the provider row knows the window
_MIN_CONTEXT = 64_000  # trigger never sits below this unless the window is smaller
_SMALL_WINDOW, _SMALL_WINDOW_RATIO = 512_000, 0.75
_MIN_TRIGGER_RATIO = 0.85
_TAIL_FLOOR, _TAIL_CAP = 10_000, 25_000
_SUMMARY_CEILING = 10_000
DEFAULT_IMAGE_COST = 1_500  # tokens per picture until provider usage teaches a better price


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    return default


def _parse_int(value: Any, default: int, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if lo is not None and parsed < lo:
        return default
    if hi is not None and parsed > hi:
        return default
    return parsed


def _parse_float(value: Any, default: float, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if lo is not None and parsed < lo:
        return default
    if hi is not None and parsed > hi:
        return default
    return parsed


def compute_threshold(effective: int, ratio: float) -> int:
    """Compute the token trigger threshold for an effective input window and ratio."""
    if effective <= 1:
        return max(1, effective)
    pct = int(effective * ratio)
    floored = max(pct, _MIN_CONTEXT)
    cap = int(effective * _MIN_TRIGGER_RATIO)
    if floored > pct and floored > cap:
        floored = max(pct, cap)
    return max(1, min(cap, effective - 1)) if floored >= effective else floored


def compute_tail_budget(context_length: int, threshold: int) -> int:
    """Compute the verbatim recent-rows token budget: 2.5% of the window clamped to
    ``[10_000, 25_000]``, held to 50% of *threshold* when *threshold* is positive."""
    if context_length <= 0:
        return _TAIL_FLOOR
    window_term = min(_TAIL_CAP, int(context_length * 0.025))
    if threshold <= 0:
        return max(_TAIL_FLOOR, window_term)
    half = int(threshold * 0.50)
    floor_lim = min(_TAIL_FLOOR, half)
    win_lim = window_term if threshold <= _MIN_SUMMARY_TOKENS else min(window_term, half)
    return max(floor_lim, win_lim)


def _require_int(owner: object, name: str, value: object, lo: int) -> None:
    # Not imported from ``_cut_planner``: a policy cached before the update validates without that module.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{type(owner).__name__}.{name} must be int, got {type(value).__name__}")
    if value < lo:
        raise ValueError(f"{type(owner).__name__}.{name} must be >= {lo}, got {value}")


@dataclass(frozen=True, slots=True)
class CompactionPolicy:
    """``compression.*``, ``model.context_length`` and ``agent.max_tokens``, parsed once per session."""

    enabled: bool
    context_length: int
    threshold: int  # compact when a request would carry this many tokens
    tail_budget: int  # tokens of verbatim recent rows
    protect_first_n: int  # rows kept ahead of the summary until the first compaction
    protect_last_n: int
    max_attempts: int  # compactions per turn
    abort_on_failure: bool  # a failed summary leaves the rows unchanged instead of a fallback
    input_window: int  # the window minus the output reservation
    image_cost: int = DEFAULT_IMAGE_COST  # tokens one picture costs on this route

    def __post_init__(self) -> None:
        for name in ("enabled", "abort_on_failure"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"CompactionPolicy.{name} must be bool, got {type(getattr(self, name)).__name__}")
        for name, lo in _POLICY_INT_FLOORS.items():
            _require_int(self, name, getattr(self, name), lo)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        window: int | None = None,
        *,
        stated: int | None = None,
        image_cost: int = DEFAULT_IMAGE_COST,
    ) -> CompactionPolicy:
        """Parse ``compression.*`` over *window*; ``model.context_length`` overrides *window*,
        and a provider-*stated* overflow window wins over both."""
        cfg = config if isinstance(config, Mapping) else {}
        section_raw = cfg.get("compression")
        section = section_raw if isinstance(section_raw, Mapping) else {}
        model_raw = cfg.get("model")
        model_cfg = model_raw if isinstance(model_raw, Mapping) else {}
        agent_raw = cfg.get("agent")
        agent_cfg = agent_raw if isinstance(agent_raw, Mapping) else {}

        cfg_ctx = _parse_int(model_cfg.get("context_length"), 0, lo=1)
        resolved_window = stated or cfg_ctx or (window if window and window > 0 else 0) or FALLBACK_CONTEXT_LENGTH
        reserve = _parse_int(agent_cfg.get("max_tokens"), 0, lo=0)
        effective = resolved_window - reserve if resolved_window - reserve > 0 else resolved_window
        ratio = _parse_float(section.get("threshold"), 0.5, lo=0.01, hi=1.0)
        if resolved_window < _SMALL_WINDOW:  # a smaller window would compact with half of it still free
            ratio = max(ratio, _SMALL_WINDOW_RATIO)
        threshold = compute_threshold(effective, ratio)
        cap = _parse_int(section.get("threshold_tokens"), 0, lo=1)
        if cap:
            threshold = min(threshold, min(cap, resolved_window))
        tail = compute_tail_budget(resolved_window, threshold)
        return cls(
            enabled=_parse_bool(section.get("enabled", True), True),
            context_length=resolved_window,
            threshold=threshold,
            tail_budget=tail,
            protect_first_n=_parse_int(section.get("protect_first_n"), 3, lo=0),
            protect_last_n=_parse_int(section.get("protect_last_n"), 20, lo=1),
            max_attempts=_parse_int(section.get("max_attempts"), 3, lo=1, hi=10),
            abort_on_failure=_parse_bool(section.get("abort_on_summary_failure", False), False),
            input_window=effective,
            image_cost=max(1, image_cost),
        )

    @property
    def soft_ceiling(self) -> int:
        """Optional tail rows may overrun the budget by half, never past a fifth of the window."""
        return tail_soft_ceiling(self.tail_budget, self.context_length)

    @property
    def max_summary_tokens(self) -> int:
        return min(int(self.context_length * 0.05), _SUMMARY_CEILING)

    def summary_budget(self, input_tokens: int) -> int:
        """Target token budget for a summary given the rough token count of the summarized slice."""
        return max(_MIN_SUMMARY_TOKENS, min(int(max(0, input_tokens) * 0.20), self.max_summary_tokens))


# A plugin engine may report a zero window, trigger, budget or row count; none may be negative.
_POLICY_INT_FLOORS: dict[str, int] = {
    "context_length": 0, "threshold": 0, "tail_budget": 0, "protect_first_n": 0, "protect_last_n": 0,
    "max_attempts": 1, "input_window": 0, "image_cost": 1,
}


# Where providers state their window in an overflow error, most specific first (vLLM's
# `max_model_len`, OpenAI's "maximum context length is N", "N tokens > M maximum", Gemini's
# "supports up to N"). An error that also talks about an output or throughput quota
# (TPM, "output tokens") is read only through context-anchored wordings, so the quota figure is
# never mistaken for the window.
_MODEL_VALUE = r"\s*(?:is\s*)?[:=(]?\s*(\d{4,})"
_MODEL_LEN = ("max_model_len" + _MODEL_VALUE, "maximum model length" + _MODEL_VALUE)
_PROMPT_WINDOW = r"\bthe prompt does not fit: it is \d+ tokens and the context is (\d{4,8})\b(?![.,]\d)"
_QUOTA_WORDS = re.compile(r"\b(?:output\s+(?:limits?|tokens?)|tokens?\s*(?:per\s+minute|/\s*min(?:ute)?)|tpm)\b")
_Q_VALUE = r"\s*(?:(?:is|of)\s*)?[:=]?\s*(\d{4,8})\b"
_Q_MAXIMUM = r"\bmax(?:imum)?\s+context(?:\s+(?:length|size|window|limit))?"
_Q_PROMPT = r"\bprompt\s+(?:is\s+)?too\s+long\s*:\s*\d+\s+tokens?\s*>\s*(\d{4,8})\s+"
_Q_END = r"(?=\s*(?:$|[.;,\n]))"
_STATED_WITH_QUOTA = tuple(re.compile(p) for p in (*_MODEL_LEN, *(
    _Q_MAXIMUM + _Q_VALUE, r"\bcontext\s+limit" + _Q_VALUE,
    r"(?:^|[.:;,\n])\s*(?:model\s+)?context\s+window" + _Q_VALUE,
    _PROMPT_WINDOW + _Q_END, _Q_PROMPT + _Q_MAXIMUM + _Q_END, _Q_PROMPT + r"(?P<bare>max(?:imum)?)" + _Q_END,
)))
_STATED = tuple(re.compile(p) for p in (*_MODEL_LEN, *(
    _PROMPT_WINDOW,
    r"(?:max(?:imum)?|limit)\s*(?:context\s*)?(?:length|size|window)?\s*(?:is|of|:)?\s*(\d{4,})",
    r"context\s*(?:length|size|window)\s*(?:is|of|:)?\s*(\d{4,})",
    r"(\d{4,})\s*(?:token)?\s*(?:context|limit)",
    r">\s*(\d{4,})\s*(?:max|limit|token)",  # "250000 tokens > 200000 maximum"
    r"(\d{4,})\s*(?:max(?:imum)?)\b",  # "200000 maximum"
    r"supports?\s+(?:only\s+)?up\s+to\s+(\d{4,})",
    # llama.cpp "available|max context size (N tokens)", Kimi "the model's context length (N tokens)", LM Studio "context
    # length of only N tokens". A bare "context length (N tokens) exceeds ..." is the request's own size, not the window.
    r"(?:(?:available|max(?:imum)?|model['’]s)\s+context\s+(?:length|size|window)\s*\(|context\s+length\s+of\s+only)\s*(\d{4,})\b",
    r"\bn_ctx\s*[:=(]\s*(\d{4,})",  # LM Studio "(n_keep: 14558 >= n_ctx: 8192)", "n_keep (15028) >= n_ctx (7424)"
    r"max(?:imum)?(?:\s+allowed)?\s+input\s+length\s+(?:of\s+)?(\d{4,})",  # Together, DeepInfra
    r"less\s+than\s+max_seq_len\s*\(\s*(\d{4,})",  # SiliconFlow
    r"range\s+of\s+input\s+length\s+should\s+be\s*\[\s*\d+\s*,\s*(\d{4,})\s*\]",  # DashScope
    r"`inputs`\s+must\s+have\s+less\s+than\s+(\d{4,})\s+tokens",  # HF TGI
)))

# A cap on how MANY messages one request may carry, whatever their size. OpenAI (16,384) and Azure OpenAI
# (2,048): "Invalid 'messages': array too long. Expected an array with maximum length 16384, but got ...";
# the Responses API names 'input'. The quotes keep 'tools' and 'messages[3].tool_calls' out: compacting
# history cannot shorten those.
MESSAGE_COUNT_LIMIT = re.compile(r"'(?:messages|input)': array too long")


def stated_window(message: str) -> int | None:
    """The window a provider's overflow error states (1,024 to 10M tokens), if it states one.

    The single parser for provider-stated windows: ``CompactionSession.on_overflow`` clamps with
    it and ``agent.model_metadata.parse_context_limit_from_error`` delegates to it."""
    lowered = message.lower()
    if MESSAGE_COUNT_LIMIT.search(lowered):
        return None  # "maximum length 2048" counts messages; read as tokens it would shrink a 1M window to 2K
    patterns = _STATED_WITH_QUOTA if _QUOTA_WORDS.search(lowered) else _STATED
    for match in filter(None, (pattern.search(lowered) for pattern in patterns)):
        # A bare prompt maximum can echo the TPM/output cap: trust it only when its value is
        # distinct from the surrounding quota details.
        if match.lastgroup == "bare":
            surrounding = lowered[:match.start()] + " " + lowered[match.end():]
            if re.search(rf"\b{match.group(1)}\b", surrounding):
                continue
        if re.match(r"\s*(?:char|byte)", lowered[match.end(1):]):  # a text or payload cap, not a token window
            continue
        limit = int(match.group(1))
        if 1024 <= limit <= 10_000_000:
            return limit
    return None
