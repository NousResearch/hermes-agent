"""Native OpenAI Responses server-side compaction on supported OpenAI routes.

``context_management=[{"type": "compaction", "compact_threshold": N}]`` makes the server
summarize older context into an opaque ``compaction`` item once the input crosses N tokens.
Official Codex OAuth tries every model by default. The direct OpenAI API
remains opt-in and limited to gpt-5.6. The local compressor stays armed as fallback
(native threshold clamped below the local trigger); compaction items
ride the ``codex_reasoning_items`` sidecar. No transport imports (shared gate, no cycles).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlsplit

from agent.codex_headers import is_official_codex_base_url
from agent.delegation_context import is_delegated_child_context
from session_rules.checkpoints import has_compaction_checkpoint, is_compaction_item as _is_compaction_item, is_usable_checkpoint
from session_rules.turns import is_compaction_summary_message, flatten_message_text
from utils import is_truthy_value

logger = logging.getLogger(__name__)

# Native compaction fires this far below the local trigger so the server gets the first shot.
LOCAL_TRIGGER_SAFETY_MARGIN = 8_192
# Fallback when automatic mode has no local trigger to follow.
DEFAULT_COMPACT_THRESHOLD = 200_000
NativeCompactionMode = bool | Literal["auto"]


def native_compaction_settings(cfg: dict[str, Any]) -> tuple[NativeCompactionMode, Optional[int]]:
    """Parse the compression section identically at startup and on live reload."""
    raw_mode = cfg.get("codex_responses_native", "auto")
    mode: NativeCompactionMode = (
        "auto" if isinstance(raw_mode, str) and raw_mode.strip().lower() == "auto"
        else isinstance(raw_mode, (str, bool, int)) and is_truthy_value(raw_mode)
    )
    raw_threshold = cfg.get("codex_responses_compact_threshold")
    threshold = _positive_int(raw_threshold, reject=(bool, float))
    if raw_threshold is not None and threshold is None:
        logger.warning(
            "Invalid compression.codex_responses_compact_threshold=%r; "
            "using the automatic threshold derived from local compression.", raw_threshold,
        )
    return mode, threshold


def apply_live_compaction_settings(agent: Any, compression: dict[str, Any]) -> None:
    """Refresh the request policy and both safety gates together, without resetting route verdicts."""
    mode, threshold = native_compaction_settings(compression)
    agent.compression_enabled = str(compression.get("enabled", True)).lower() in {"true", "1", "yes"}
    agent.compression_checkpoint_required = is_truthy_value(compression.get("checkpoint_required"))
    agent.codex_responses_native_compaction = mode
    agent.codex_responses_compact_threshold = threshold


def is_codex_compaction_route(agent: Any) -> bool:
    """Only the official subscription Responses route participates in automatic opt-in."""
    return (
        getattr(agent, "api_mode", None) == "codex_responses"
        and (getattr(agent, "provider", None) or "").strip().lower() == "openai-codex"
        and is_official_codex_base_url(getattr(agent, "base_url", None) or "")
    )


def native_compaction_enabled(agent: Any) -> bool:
    """Resolve the policy against the live destination, including model switches and fallbacks."""
    if getattr(agent, "_native_compaction_rejected", False) is True:
        return False
    mode = getattr(agent, "codex_responses_native_compaction", False)
    return mode is True or (mode == "auto" and is_codex_compaction_route(agent))


def is_native_compaction_model(
    model: Optional[str], *, provider: Optional[str] = None, base_url: Optional[str] = None,
) -> bool:
    """Decide whether to request compaction, not whether the model will emit a checkpoint."""
    model = (model or "").strip()
    if not model:
        return False
    if (provider or "").strip().lower() == "openai-codex":
        return is_official_codex_base_url(base_url or "")
    # Older direct API models can stall instead of rejecting context_management.
    return "gpt-5.6" in model.lower()


def resolve_native_compaction_capabilities(
    *, model: Optional[str], base_url: Optional[str], provider: Optional[str] = None, is_codex_backend: bool = False,
) -> dict[str, bool]:
    """Resolve the native-compaction capability for a runtime destination (a resolved ``False``
    is distinct from "unresolved" and must survive model switches unchanged)."""
    direct_default = (provider or "").strip().lower() == "openai" and not base_url
    return {"native_compaction": is_native_compaction_model(model, provider=provider, base_url=base_url) and (
        direct_default or is_direct_openai_route(base_url, is_codex_backend=is_codex_backend))}


def is_direct_openai_route(base_url: Optional[str], *, is_codex_backend: bool = False) -> bool:
    """True for api.openai.com or the ChatGPT Codex backend — nothing else."""
    if is_codex_backend:
        return True
    try:
        hostname = (urlsplit(base_url or "").hostname or "").lower()
    except ValueError:
        return False
    return hostname == "api.openai.com"


def _positive_int(value: Any, *, reject: tuple = (bool,)) -> Optional[int]:
    """``int(value)`` when it is a positive integer-like (never a bool), else None."""
    if value is None or isinstance(value, reject):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def resolve_compact_threshold(configured_threshold: Any, local_trigger_tokens: Any = None) -> int:
    """Resolve automatic mode or clamp an explicit native threshold.

    Omitted/invalid follows the local compressor trigger minus the safety margin. An
    explicit positive integer is absolute unless it must be clamped so native compaction
    fires first. Booleans are never thresholds.
    """
    local = _positive_int(local_trigger_tokens)
    upper = None if local is None else max(
        1_024, local - LOCAL_TRIGGER_SAFETY_MARGIN if local > LOCAL_TRIGGER_SAFETY_MARGIN else int(local * 0.8))
    configured = _positive_int(configured_threshold, reject=(bool, float))
    if configured is None:
        return upper if upper is not None else DEFAULT_COMPACT_THRESHOLD
    if upper is None:
        return configured
    return max(1_024, min(configured, upper))


_checkpoint_suppression_logged = False


def _warn_native_compaction_suppressed_by_checkpoint_gate() -> None:
    """Log once per process; the suppression itself is re-evaluated per request."""
    global _checkpoint_suppression_logged
    if not _checkpoint_suppression_logged:
        _checkpoint_suppression_logged = True
        logger.warning(
            "compression.checkpoint_required is enabled: server-side native "
            "compaction (context_management) is disabled for this agent so the "
            "checkpoint-aware Hermes compressor stays authoritative."
        )


def native_compaction_context_management(agent: Any, *, is_codex_backend: bool, is_xai_responses: bool = False,
                                         endpoint: Any = None) -> Optional[list[dict[str, Any]]]:
    """Return the ``context_management`` payload for this request, or None ("do not send").

    ``endpoint`` is the route's ``ResponsesEndpointQuirks``; ``native_compaction=False`` never sends.

    Re-check each request so a route switch or provider rejection takes effect next call.
    """
    capabilities = getattr(agent, "runtime_capabilities", None)
    if isinstance(capabilities, dict) and not capabilities.get("native_compaction", False):
        return None
    # compression.enabled: false disables ALL automatic compaction, native included.
    if not native_compaction_enabled(agent) or not getattr(agent, "compression_enabled", True):
        return None
    # Server-side compaction is a lossy boundary the provider owns (no pre-compress checkpoint
    # can run first), so the checkpoint-aware compressor stays authoritative. Explicit-True
    # matches compress_context().
    if getattr(agent, "compression_checkpoint_required", False) is True:
        _warn_native_compaction_suppressed_by_checkpoint_gate()
        return None
    if is_xai_responses or (endpoint is not None and not endpoint.native_compaction) or not is_native_compaction_model(
        getattr(agent, "model", None), provider=getattr(agent, "provider", None),
        base_url=getattr(agent, "base_url", None),
    ):
        return None
    trusted_proxy = bool(getattr(agent, "capabilities", {}).get("openai_native_compaction", False))
    if not trusted_proxy and not is_direct_openai_route(getattr(agent, "base_url", None), is_codex_backend=is_codex_backend):
        return None

    compressor = getattr(agent, "context_compressor", None)
    local_trigger = getattr(compressor, "threshold_tokens", None) if compressor is not None else None
    threshold = resolve_compact_threshold(getattr(agent, "codex_responses_compact_threshold", None), local_trigger)
    return [{"type": "compaction", "compact_threshold": threshold}]


# Retention budgets for plaintext user messages / local summaries carried across a native
# compaction boundary (mirrors Codex CLI's RETAINED_MESSAGE_TOKEN_BUDGET).
RETAINED_USER_MESSAGE_TOKEN_BUDGET = 64_000
RETAINED_SUMMARY_TOKEN_BUDGET = 32_000


def _approx_tokens(text: str) -> int:
    """Retention cost of one carried-over text; never 0 so an empty item still consumes budget."""
    from agent.model_metadata import estimate_tokens_rough
    return max(1, estimate_tokens_rough(text))


def _text_within_budget(text: str, budget: int, *, tail: bool) -> str:
    """Longest prefix (or child brief suffix) fitting the same multilingual cost as retention."""
    from agent.model_metadata import CHARS_PER_TOKEN

    def take(size: int) -> str:
        return text[len(text) - size:] if tail else text[:size]

    lo, hi = 0, min(len(text), max(0, budget) * CHARS_PER_TOKEN)
    if text.isascii():
        return take(hi)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _approx_tokens(take(mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return take(lo)


def _extract_item_text(item: Any) -> Optional[str]:
    """Measurable text from a Responses item (string/multipart/metadata), or None."""
    if not isinstance(item, dict):
        return None
    content = item.get("content")
    if content is None and "output_text" in item:
        content = item.get("output_text")
    if isinstance(content, str):
        return content if content.strip() else None
    if not isinstance(content, list):
        return None
    parts = []
    for part in content:
        candidates: tuple = (part,)  # non-str, non-dict parts filter out below
        if isinstance(part, dict):
            part_meta = part.get("metadata")
            candidates = (part.get("text") or part.get("input_text") or part.get("output_text"),
                          part_meta.get("text") if isinstance(part_meta, dict) else None)
        parts.extend(c.strip() for c in candidates if isinstance(c, str) and c.strip())
    text = " ".join(parts)
    return text if text.strip() else None


def _input_text_parts_cost(content: Any) -> Optional[int]:
    """Measure only the adapter-owned text-only shape, including whitespace and empty parts."""
    if not isinstance(content, list) or not content or not all(
        isinstance(part, dict) and part.get("type") == "input_text"
        and isinstance(part.get("text"), str) for part in content
    ):
        return None
    return sum(_approx_tokens(part["text"]) for part in content)


def _truncate_input_text_parts(content: list[dict[str, Any]], budget: int, *, tail: bool) -> list[dict[str, Any]]:
    """Keep part order and metadata even when allocating the budget from the end."""
    head = []
    for part in reversed(content) if tail else content:
        text = part["text"]
        cost = _approx_tokens(text)
        if cost > budget:
            kept = _text_within_budget(text, budget, tail=tail)
            if kept:
                head.append({**part, "text": kept})
            break
        head.append(part)
        budget -= cost
    return head[::-1] if tail else head


def _recall_tail(source: Any) -> Optional[tuple[int, int, int]]:
    """The ``(plugin, owned, after)`` lengths ``build_api_messages`` recorded on a user row's request copy
    (``memory_context.owned_recall_tail``), or ``None``."""
    tail = source.get("_recall_tail") if isinstance(source, dict) else None
    if isinstance(tail, list) and len(tail) in (2, 3) and all(type(x) is int and x >= 0 for x in tail) and tail[1] > 0:
        return tail[0], tail[1], tail[2] if len(tail) == 3 else 0
    return None


def _cut_keeping_recall(content: Any, budget: int, tail: tuple[int, ...]) -> Any:
    """``content`` cut to ``budget`` like the full-injection control ``[ask, recall, plugin]``, emitted as ``[ask, recall-less
    plugin prefix, recall]``: the row is composed ``[ask, plugin, recall]`` (the recall last, so it is the newest fence),
    and the control keeps exactly the ask and the plugin prefix this keeps, plus the whole recall block. The same
    characters, so the same cost; the existing budget functions decide the cut. In a list row the recall part may be
    followed by ``after`` wire-only parts (the memory note): they stay where they are and are kept exactly as the control
    keeps them. When the control itself cannot keep the whole ask and recall, its own head is returned (the pre-existing
    outcome). ``None`` when the shape disagrees with the recorded tail (the caller cuts as before)."""
    plugin_len, owned_len = tail[0], tail[1]
    after = tail[2] if len(tail) > 2 else 0
    if isinstance(content, str):
        at, last = -1, content
    else:
        at = len(content) - 1 - after if isinstance(content, list) else -1
        last = content[at].get("text") if at >= 0 and isinstance(content[at], dict) else None
    if not isinstance(last, str) or plugin_len + owned_len > len(last) or not last.endswith("</memory-context>"):
        return None
    cut = len(last) - plugin_len - owned_len
    ask, plugin, owned = last[:cut], last[cut:len(last) - owned_len], last[len(last) - owned_len:]
    control = ask + owned + plugin
    if isinstance(content, str):
        parts, kept = None, _text_within_budget(control, budget, tail=False)
    else:
        parts = _truncate_input_text_parts([*content[:at], {**content[at], "text": control}, *content[at + 1:]], budget, tail=False)
        if len(parts) <= at:  # the budget ran out before this part: nothing of it is kept either way
            return parts
        kept = parts[at]["text"]
    if len(kept) >= len(ask) + len(owned) and kept.startswith(ask + owned):
        kept = ask + plugin[:len(kept) - len(ask) - len(owned)] + owned
    return kept if parts is None else [*parts[:at], {**parts[at], "text": kept}, *parts[at + 1:]]


def _has_retainable_image_content(item: Any) -> bool:
    """True for a converted Responses message with a valid ``input_image`` part (only the
    adapter-owned shape counts, so empty multipart placeholders never become durable history)."""
    content = item.get("content") if isinstance(item, dict) else None
    return isinstance(content, list) and any(
        isinstance(part, dict) and str(part.get("type") or "").strip().lower() == "input_image"
        and isinstance(part.get("image_url"), str) and part["image_url"].strip() for part in content
    )


# Canonical provenance check. Deliberately NOT a second heuristic (no underscore-key scan,
# no ad-hoc headings) — either could promote adversarial content to durable history.
_is_summary_item = is_compaction_summary_message


def _delegated_brief(rows: list[dict[str, Any]], sources: list[Any]) -> Optional[dict[str, Any]]:
    """The contract and goal end the brief. Prefill examples can precede it."""
    if not is_delegated_child_context():
        return None
    first = None
    for row, source in zip(rows, sources):
        if not isinstance(row, dict) or row.get("role") != "user":
            continue
        if isinstance(source, dict) and source.get("_delegated_brief"):
            return row
        if first is None:
            first = row
    return first  # Unprefilled history starts with the brief.


def prune_pre_checkpoint_items(
    items: list[dict[str, Any]],
    retained_user_token_budget: int = RETAINED_USER_MESSAGE_TOKEN_BUDGET,
    retained_summary_token_budget: int = RETAINED_SUMMARY_TOKEN_BUDGET,
    enable_summary_retention: bool = True, item_sources: Optional[list[Any]] = None,
) -> list[dict[str, Any]]:
    """Restructure Responses input around the newest compaction checkpoint.

    The server drops every input item preceding a replayed ``compaction`` item, erasing the
    user's plaintext asks and any local-compression summary. Rebuild as::

        [checkpoint run] + [retained user & summary messages (newest-first budget)] + [post]

    - The NEWEST contiguous run of checkpoints wins; relative order is preserved.
    - User messages are kept verbatim within ``retained_user_token_budget``; the boundary
      message keeps its head (delegated brief: tail) when it only partially fits (strings or text-only typed
      ``input_text`` parts, preserving part metadata). An oversized unsupported/mixed-content
      boundary stops older user retention rather than substituting an older ask. A recognized
      image-only user message is retained whole at one-token cost.
    - Summaries are retained whole within ``retained_summary_token_budget``, never sliced
      (framing would corrupt) and never duplicated.
    - ``item_sources`` (parallel to ``items``) is the raw chat message each item came from.
      Conversion can be lossy for summaries (merge-into-tail carrier → typed
      ``function_call_output``; assistant carrier shadowed by a stale replay), so a source
      that is itself a canonical summary carrier is read from the SOURCE and retained as a
      synthesized ``role="assistant"`` message.
    - ``enable_summary_retention`` is a test override, not a config surface.

    The server drops every input item that precedes a replayed ``compaction`` item (live-verified Aug 2026),
    so sending pre-checkpoint history is dead weight AND silently erases the user's plaintext asks —
    including any local-compression summary the agent already produced, which previously vanished here
    because it carries ``role="assistant"``, not ``"user"`` (#90975).
    A summary is never byte/character-sliced: Hermes summaries carry structural framing (handoff prefix, end
    marker, merge-into-tail delimiters) that a blind slice can corrupt, so one that doesn't fit whole is
    dropped instead. A summary already retained once (identical text) is never duplicated, so repeated
    checkpoints stay idempotent. - ``enable_summary_retention`` is a function-level override (used by tests
    and callers that need the pre-#90975 behavior back); it is not wired to a user-facing config surface.
    Without ``item_sources`` (default), retention only sees what survived conversion, matching pre-#90976
    behavior (#90976).
    """
    if not isinstance(items, list) or not items:
        return items
    last_cp = max((i for i, item in enumerate(items) if is_usable_checkpoint(item)), default=None)
    if last_cp is None:
        return items
    first_cp = last_cp
    while first_cp > 0 and is_usable_checkpoint(items[first_cp - 1]):
        first_cp -= 1

    pre = items[:first_cp]
    has_sources = isinstance(item_sources, list) and len(item_sources) == len(items)
    pre_sources: list[Any] = item_sources[:first_cp] if has_sources else [None] * len(pre)
    brief = _delegated_brief(pre, pre_sources)

    retained_reversed: list[dict[str, Any]] = []
    user_remaining = max(0, int(retained_user_token_budget))
    summary_remaining = max(0, int(retained_summary_token_budget))
    seen_summary_texts: set = set()

    def _retain_summary(text: Optional[str], retained_item: dict[str, Any]) -> None:
        """Retain a summary whole when it fits the budget and is not a duplicate (never sliced)."""
        nonlocal summary_remaining
        if not text or summary_remaining <= 0 or text in seen_summary_texts:
            return
        cost = _approx_tokens(text)
        if cost <= summary_remaining:
            seen_summary_texts.add(text)
            retained_reversed.append(retained_item)
            summary_remaining -= cost

    for item, source in zip(reversed(pre), reversed(pre_sources)):
        if not isinstance(item, dict):
            continue
        # Source-based detection sees past a lossy conversion; it only fires
        # when the source itself is a provenance-tagged summary carrier.
        # Canonical source-based summary detection: reads the ORIGINAL chat message's own content, so it
        # sees past a lossy conversion (a typed `function_call_output` wrapper, or a stale exact-replay
        # message) that erased the summary from `item` itself (#90976).
        if enable_summary_retention and isinstance(source, dict) and _is_summary_item(source):
            text = flatten_message_text(source.get("content"))
            _src_role = source.get("role")
            _retain_summary(text if text.strip() else None,
                            {"type": "message", "role": _src_role if _src_role in ("user", "assistant") else "assistant",
                             "content": text})
            continue
        # Typed non-message items never carry role=user or a summary flag.
        if "type" in item and item.get("type") != "message":
            continue
        is_summary = enable_summary_retention and _is_summary_item(item)
        is_user = item.get("role") == "user"
        if not is_user and not is_summary:
            continue
        text = _extract_item_text(item)
        if text is None:
            if not (is_user and _has_retainable_image_content(item)):
                continue
            text = ""
        if is_summary:
            _retain_summary(text, item)
        elif user_remaining > 0:
            content = item.get("content")
            parts_cost = _input_text_parts_cost(content)
            cost = parts_cost if parts_cost is not None else _approx_tokens(text)
            if cost <= user_remaining:
                retained_reversed.append(item)
                user_remaining -= cost
            else:
                # A row carrying this turn's recall as its last part keeps that block whole (_cut_keeping_recall).
                tail = _recall_tail(source) if item is not brief and (isinstance(content, str) or parts_cost is not None) else None
                reserved = _cut_keeping_recall(content, user_remaining, tail) if tail is not None else None
                if isinstance(content, str):
                    head = reserved if reserved is not None else _text_within_budget(content, user_remaining, tail=item is brief)
                    keep = bool(head.strip())
                elif parts_cost is not None:
                    head = reserved if reserved is not None else _truncate_input_text_parts(content, user_remaining, tail=item is brief)
                    keep = any(part["text"].strip() for part in head)
                else:
                    keep = False
                if keep:
                    retained_reversed.append({**item, "content": head})
                # A non-truncatable boundary (e.g. text + image) must not let
                # an older completed ask replace the newer oversized ask.
                user_remaining = 0

    result = items[first_cp : last_cp + 1] + list(reversed(retained_reversed)) + items[last_cp + 1 :]
    logger.debug("Pruned pre-checkpoint items: %d input -> %d retained (user_rem=%d, summary_rem=%d)",
                 len(items), len(result), user_remaining, summary_remaining)
    return result


_REJECTION_MARKERS = (
    "unknown", "unsupported", "invalid", "unexpected", "not permitted",
    "not allowed", "unrecognized", "extra field", "no such", "bad request",
    "not supported",
)


def is_native_compaction_rejection(error: Any, status_code: Any = None) -> bool:
    """True when a provider error is a STRUCTURED rejection of ``context_management``.

    Drives one-shot recovery (strip, disable for the route, retry), so matching is narrow:
    a transient 5xx that merely ECHOES the request must not downgrade native compaction.
    Requires ``status_code`` 400 (or unknown) AND the field name with rejection language.

    See #82777.
    * ``status_code`` is 400 (or unknown/None — some transports surface only a message string; field-name
    matching alone is then the best available signal, preserving pre-#82777 behavior for them), and * the
    error text names ``context_management`` / ``compact_threshold`` alongside rejection language ("unknown",
    "unsupported", "invalid", "unexpected", "not permitted"...). A bare field-name echo without rejection
    language does not match.
    """
    text = str(error or "").lower()
    if "context_management" not in text and "compact_threshold" not in text:
        return False
    try:
        if status_code is not None and int(status_code) != 400:
            return False
    except (TypeError, ValueError):
        pass
    return any(marker in text for marker in _REJECTION_MARKERS)


def merge_interim_reasoning_items(prior_items: Any, new_items: Any) -> list[dict[str, Any]]:
    """Merge ``codex_reasoning_items`` across Codex incomplete-continuation dedup.

    A checkpoint on the EARLIER response is not re-emitted by the continuation, so a blind
    overwrite drops the only copy: newer items win, prior checkpoints are prepended unless
    the newer payload has its own.
    Persistent timing items (``reasoning_deadline`` …) of the earlier response are kept too, ids intact:
    the continuation does not re-emit them, and without them replay loses the turn's absolute deadline.
    """
    from agent.codex_responses_adapter import _TIMING_ITEM_TYPES
    prior = prior_items if isinstance(prior_items, list) else []
    new_list = list(new_items) if isinstance(new_items, list) else []
    keep_checkpoints = not has_compaction_checkpoint(new_list)
    new_ids = {item.get("id") for item in new_list if isinstance(item, dict) and item.get("id")}
    kept = [item for item in prior if (keep_checkpoints and _is_compaction_item(item)) or (
        isinstance(item, dict) and item.get("type") in _TIMING_ITEM_TYPES
        and not (item.get("id") in new_ids or item in new_list))]
    return kept + new_list
