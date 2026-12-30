"""``compression.*`` and the context window parsed once into a frozen ``CompactionPolicy``, and the
pure cut planner that turns a transcript snapshot plus that policy into a ``CutPlanFact``."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
# Re-exported API; in-tree callers import agent.compaction._in_place directly (its docstring says why).
from agent.compaction._in_place import (
    IN_PLACE_DEPRECATION_WARNING,
    in_place_compaction,
)
from agent.compaction.cut_plan import (
    align_boundary_backward,
    align_boundary_forward,
    find_last_assistant_idx,
    find_last_user_idx,
    is_real_user_turn,
    walk_tail_budget,
)
from session_rules import turns as _turns

FALLBACK_CONTEXT_LENGTH = 256_000  # when neither config nor the provider row knows the window
_MIN_CONTEXT = 64_000  # trigger never sits below this unless the window is smaller
_SMALL_WINDOW, _SMALL_WINDOW_RATIO = 512_000, 0.75
_MIN_TRIGGER_RATIO = 0.85
_TAIL_FLOOR, _TAIL_CAP, _TAIL_SHARE = 10_000, 25_000, 0.20
_MIN_SUMMARY_TOKENS, _SUMMARY_CEILING = 2_000, 10_000
# Hard floor of verbatim recent rows when the budget is exhausted; the full protect_last_n would
# recreate the nothing-compactable large-tool-output case.
MAX_TAIL_MESSAGE_FLOOR = 8
# The lean tail never claims more than this share of the trigger. A configured ``threshold_tokens`` (or aux
# summariser ceiling) far below the window left the 10K floor at 83% of a 12K trigger, and the 2.5%-of-window term at
# 216% of it on a 1M window, so head + summary + tail stayed over threshold and every pre-API pass refused as "would
# grow" (the window-side twin is ``_TAIL_SHARE``).
TAIL_MAX_THRESHOLD_FRACTION = 0.50
# Wire overhead one empty row costs in the tail walk (``_estimate_msg_budget_tokens({})``).
ROW_OVERHEAD_TOKENS = 10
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


def tail_soft_ceiling(tail_budget: int, context_length: int) -> int:
    """Optional tail rows may overrun *tail_budget* by 1.5x so whole rows are kept, but never past a fifth
    of a known window; required anchors and atomic tool groups may still exceed it."""
    ceiling = int(tail_budget * 1.5)
    if context_length > 0:
        ceiling = min(ceiling, int(context_length * _TAIL_SHARE))
    return max(ceiling, tail_budget)


def lean_trigger_limit(tokens: int, threshold: int, *, floor: bool = False) -> int:
    """Apply the lean trigger share to the nominal budget and to the optional whole-row allowance."""
    if threshold <= 0 or (not floor and threshold <= _MIN_SUMMARY_TOKENS):
        return tokens
    return min(tokens, int(threshold * TAIL_MAX_THRESHOLD_FRACTION))


def min_tail_rows(n_messages: int, head_end: int, protect_last_n: int) -> int:
    """Rows the tail keeps whatever their price: ``protect_last_n`` capped at :data:`MAX_TAIL_MESSAGE_FLOOR`,
    leaving at least two non-head rows summarizable so a tiny middle still saves something."""
    available = max(0, n_messages - head_end - 1)
    if available <= 1:
        return 0
    floor = max(3, min(protect_last_n, MAX_TAIL_MESSAGE_FLOOR))
    return min(floor, max(3, available - 2), available)


def _require_int(owner: object, name: str, value: object, lo: int) -> None:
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


@dataclass(frozen=True, slots=True)
class CutPlanFact:
    """Where one transcript snapshot is cut: head ``[0, head_end)``, summarized middle
    ``[head_end, tail_start)``, verbatim tail ``[tail_start, n_messages)``. Pure data, no row references."""

    n_messages: int
    head_end: int
    tail_start: int
    min_tail: int = 0  # rows the tail keeps whatever their price
    soft_ceiling: int = 0  # token ceiling for optional tail rows
    split_active_turn: bool = False  # an oversized active turn was cut mid-turn instead of anchoring its request

    def __post_init__(self) -> None:
        for name in ("n_messages", "head_end", "tail_start", "min_tail", "soft_ceiling"):
            _require_int(self, name, getattr(self, name), 0)
        if not isinstance(self.split_active_turn, bool):
            raise TypeError("CutPlanFact.split_active_turn must be bool")
        if not self.head_end <= self.tail_start <= self.n_messages:
            raise ValueError(
                f"CutPlanFact needs 0 <= head_end <= tail_start <= n_messages, got "
                f"{self.head_end}, {self.tail_start}, {self.n_messages}"
            )

    @property
    def middle_range(self) -> range:
        return range(self.head_end, self.tail_start)

    @property
    def middle_count(self) -> int:
        return self.tail_start - self.head_end

    @property
    def is_empty(self) -> bool:
        return self.tail_start == self.head_end


Row = dict[str, Any]
Pricer = Callable[[int], int]


def plan_head_end(messages: Sequence[Row], protect_first_n: int) -> int:
    """First compressible index: the system prompt plus *protect_first_n* rows, pushed past orphan tool results;
    ``len(messages)`` when the protected head covers the whole transcript."""
    n = len(messages)
    head = (1 if messages and messages[0].get("role") == "system" else 0) + max(0, protect_first_n)
    return n if head >= n else align_boundary_forward(messages, head)


def _turn_pair_end(messages: Sequence[Row], user_idx: int) -> int:
    idx = user_idx + 1
    if idx >= len(messages) or messages[idx].get("role") != "assistant":
        return idx
    return align_boundary_forward(messages, idx + 1)


def _user_anchored_cut(messages: Sequence[Row], cut: int, head_end: int) -> int:
    """Keep the latest actionable user turn in the tail; when the ``head_end + 1`` clamp would strand it without
    its reply, push past the whole turn pair so the completed pair is summarized together (#22523)."""
    last_user = find_last_user_idx(messages, head_end)
    if last_user < 0 or last_user >= cut:
        return cut
    adjusted = max(last_user, head_end + 1)
    return max(_turn_pair_end(messages, last_user), head_end + 1) if adjusted > last_user else adjusted


def _assistant_anchored_cut(
    messages: Sequence[Row], cut: int, head_end: int, price: Pricer, *,
    allow_split_turn: bool, soft_ceiling: int, is_summary: Callable[[Any], bool],
) -> int:
    """Keep the latest visible assistant reply in the tail, unless (under *allow_split_turn*) the reply turn's
    tool-call span is over the soft ceiling (#131412)."""
    # Circular at module level: transcript_anchors -> model_metadata -> error_classifier -> policy.
    from agent.compaction.transcript_anchors import _reply_turn_start_candidates

    last_asst = find_last_assistant_idx(messages, head_end, is_summary=is_summary)
    if last_asst < 0:
        return cut
    for anchor in _reply_turn_start_candidates(
        list(messages), last_asst, is_summary, lower_bound=head_end, is_real_user=is_real_user_turn,
    ):
        if anchor >= cut:
            return cut
        new_cut = max(align_boundary_backward(messages, anchor), head_end + 1)
        if not (
            new_cut < cut and allow_split_turn
            and any(messages[i].get("tool_calls") for i in range(new_cut, cut))
            and sum(map(price, range(new_cut, cut))) > soft_ceiling
        ):
            return new_cut
    return cut


def _progress_floor(messages: Sequence[Row], head_end: int, cut: int, is_summary: Callable[[Any], bool]) -> int:
    """Lowest cut that leaves the window a row the handoff scan keeps (else ``empty_post_handoff_window``)."""
    floor = head_end + 1
    newest = next((i for i in range(len(messages) - 1, head_end - 1, -1) if is_summary(messages[i])), -1)
    if newest < 0 or not all(map(is_summary, messages[head_end:max(cut, newest + 1)])):
        return floor
    raised = align_boundary_forward(messages, newest + 2)
    last_user = find_last_user_idx(messages, newest + 1)
    return floor if raised >= len(messages) or 0 <= last_user < raised else raised


def plan_compaction_cut(
    messages: Sequence[Row],
    policy: CompactionPolicy,
    *,
    price: Pricer,
    protect_first_n: int | None = None,
    lean: bool = True,
    allow_split_turn: bool = True,
    row_overhead: int = ROW_OVERHEAD_TOKENS,
    is_summary: Callable[[Any], bool] = _turns._is_context_summary_message,
) -> CutPlanFact:
    """Cut *messages* by *policy*: a pure function of the snapshot, the policy and the per-row *price*.

    *protect_first_n* overrides ``policy.protect_first_n`` (the compressor decays it after the first
    compaction); *lean* applies the lean trigger share to optional tail rows. The tail walk keeps
    ``min_tail_rows`` rows, accepts optional rows up to the soft ceiling, never splits an
    ``assistant(tool_calls)`` from its results, keeps the latest user turn and visible assistant reply,
    and always leaves the newest row in the tail. Covers the single-user-anchor configuration
    (``min_tail_user_messages == 1``) without unread delegation results.
    """
    # Circular at module level: attempt -> context_compressor -> policy.
    from agent.compaction.attempt import _is_text_only_content

    n = len(messages)
    head_end = plan_head_end(messages, policy.protect_first_n if protect_first_n is None else protect_first_n)
    if head_end >= n:
        return CutPlanFact(n_messages=n, head_end=n, tail_start=n)
    budget = policy.tail_budget
    min_tail = min_tail_rows(n, head_end, policy.protect_last_n)
    soft = tail_soft_ceiling(budget, policy.context_length)
    optional = lean_trigger_limit(soft, policy.threshold) if lean else soft
    # The continuity floor wins when even the wire overhead of empty rows exceeds the ceiling.
    walk_floor = 0 if soft >= min_tail * row_overhead else min_tail
    cut, accumulated = walk_tail_budget(messages, head_end, optional, walk_floor, cut_at_break=False, price=price)
    if cut <= head_end and 0 < accumulated <= soft:
        # The whole transcript fits the soft ceiling: re-cut by the raw budget so a worthwhile middle exists (#40803).
        cut, _ = walk_tail_budget(messages, head_end, budget, min_tail, cut_at_break=True, price=price)
    cut = min(cut, n - max(walk_floor, 1))  # the newest row never leaves the tail
    if cut <= head_end:
        cut = max(n - min_tail, head_end + 1)
    cut = align_boundary_backward(messages, cut)
    last_user = find_last_user_idx(messages, head_end)
    user_cut = _user_anchored_cut(messages, cut, head_end)
    split = (
        allow_split_turn
        and user_cut < cut
        and _is_text_only_content(messages[last_user].get("content"))
        and price(last_user) <= soft
        and any(messages[i].get("tool_calls") for i in range(last_user, cut))
        and walk_tail_budget(messages, user_cut, soft, 0, cut_at_break=False, price=price)[0] > user_cut
    )
    if not split:
        cut = _assistant_anchored_cut(
            messages, user_cut, head_end, price,
            allow_split_turn=allow_split_turn, soft_ceiling=soft, is_summary=is_summary,
        )
    cut = min(n, align_boundary_forward(messages, max(cut, _progress_floor(messages, head_end, cut, is_summary))))
    return CutPlanFact(
        n_messages=n, head_end=head_end, tail_start=cut, min_tail=min_tail, soft_ceiling=soft, split_active_turn=split,
    )


# Where providers state their window in an overflow error, most specific first (vLLM's
# `max_model_len`, OpenAI's "maximum context length is N", "N tokens > M maximum", Gemini's
# "supports up to N"). An error that also talks about an output or throughput quota
# (TPM, "output tokens") is read only through context-anchored wordings, so the quota figure is
# never mistaken for the window.
_MODEL_VALUE = r"\s*(?:is\s*)?[:=(]?\s*(\d{4,})"
_MODEL_LEN = ("max_model_len" + _MODEL_VALUE, "maximum model length" + _MODEL_VALUE)
_QUOTA_WORDS = re.compile(r"\b(?:output\s+(?:limits?|tokens?)|tokens?\s*(?:per\s+minute|/\s*min(?:ute)?)|tpm)\b")
_Q_VALUE = r"\s*(?:(?:is|of)\s*)?[:=]?\s*(\d{4,8})\b"
_Q_MAXIMUM = r"\bmax(?:imum)?\s+context(?:\s+(?:length|size|window|limit))?"
_Q_PROMPT = r"\bprompt\s+(?:is\s+)?too\s+long\s*:\s*\d+\s+tokens?\s*>\s*(\d{4,8})\s+"
_Q_END = r"(?=\s*(?:$|[.;,\n]))"
_STATED_WITH_QUOTA = tuple(re.compile(p) for p in (*_MODEL_LEN, *(
    _Q_MAXIMUM + _Q_VALUE, r"\bcontext\s+limit" + _Q_VALUE,
    r"(?:^|[.:;,\n])\s*(?:model\s+)?context\s+window" + _Q_VALUE,
    _Q_PROMPT + _Q_MAXIMUM + _Q_END, _Q_PROMPT + r"(?P<bare>max(?:imum)?)" + _Q_END,
)))
_STATED = tuple(re.compile(p) for p in (*_MODEL_LEN, *(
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
