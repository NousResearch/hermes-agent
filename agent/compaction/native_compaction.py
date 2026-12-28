"""Native OpenAI Responses server-side compaction on supported OpenAI routes.

``context_management=[{"type": "compaction", "compact_threshold": N}]`` makes the server
summarize older context into an opaque ``compaction`` item once the input crosses N tokens.
Official Codex OAuth tries every model by default. The direct OpenAI API
remains opt-in and limited to gpt-5.6. The local compressor stays armed as fallback
(native threshold clamped below the local trigger); compaction items
ride the ``codex_reasoning_items`` sidecar. Manual ``/compress`` uses the same gate to send a
``compaction_trigger`` item (see the section at the end). No eager transport imports (shared gate, no cycles).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List, Literal, Optional
from urllib.parse import urlsplit

from agent.codex_headers import is_official_codex_base_url
from agent.delegation_context import is_delegated_child_context
from agent.turn_surface_tools import request_tools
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


def _elide_summary_to_budget(text: str, budget_tokens: int) -> Optional[str]:
    """Shorten only the handoff body, never the framing or a following live request."""
    from agent.compaction.attempt import elide_keeping_skill_safety_rule
    from session_rules.turns import (
        LEGACY_SUMMARY_PREFIX, SUMMARY_PREFIX, _HISTORICAL_SUMMARY_PREFIXES,
        _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER,
        classify_summary_content,
    )

    head = text.lstrip()
    if head.startswith(_MERGED_PRIOR_CONTEXT_HEADER):
        # Prior context can itself contain a complete older handoff.
        _, delimiter, head = head.rpartition(_MERGED_SUMMARY_DELIMITER)
        if not delimiter:
            return None
        head = head.lstrip()
    elif _MERGED_SUMMARY_DELIMITER in head:
        return None  # A quoted delimiter is not a reliable boundary.
    prefixes = (SUMMARY_PREFIX, LEGACY_SUMMARY_PREFIX, *_HISTORICAL_SUMMARY_PREFIXES)
    prefix = next((p for p in prefixes if head.startswith(p)), None)
    if not prefix:
        return None
    body, marker, live_tail = head[len(prefix):].partition(_SUMMARY_END_MARKER)
    if not marker:
        return None
    body = body.removeprefix("\n").rstrip()

    def render(limit: int) -> str:
        return f"{prefix}\n{elide_keeping_skill_safety_rule(body, limit)}\n\n{marker}{live_tail}"

    low, high = 0, len(body)
    # After shedding prior context the whole body may fit, even when the
    # elision marker alone would be longer than that body.
    if _approx_tokens(render(high)) <= budget_tokens:
        low = high
    elif _approx_tokens(render(0)) > budget_tokens:
        return None
    while low < high:
        mid = (low + high + 1) // 2
        if _approx_tokens(render(mid)) <= budget_tokens:
            low = mid
        else:
            high = mid - 1
    # Omitted-count digit transitions can shorten the marker (1,000 -> 999).
    for _ in range(4):
        if low >= len(body) or _approx_tokens(render(low + 1)) > budget_tokens:
            break
        low += 1
    candidate = render(low)
    if _approx_tokens(candidate) > budget_tokens or classify_summary_content(candidate) != "standalone":
        return None
    return candidate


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
    - Within ``retained_summary_token_budget``, keep summaries whole when possible.
      Until one is retained, try eliding oversized handoffs newest first (#177870,
      #131788 parity). Drop unsafe framing and multipart items rather than blindly
      slicing the prefix, end marker or live request (#90975). Never duplicate a summary.
    - ``item_sources`` (parallel to ``items``) is the raw chat message each item came from.
      Conversion can be lossy for summaries (merge-into-tail carrier → typed
      ``function_call_output``; assistant carrier shadowed by a stale replay), so a source
      that is itself a canonical summary carrier is read from the SOURCE and retained as a
      synthesized string message in its original user or assistant role (otherwise assistant).
    - ``enable_summary_retention`` is a test override, not a config surface.

    The server drops every input item that precedes a replayed ``compaction`` item (live-verified Aug 2026),
    so sending pre-checkpoint history is dead weight AND silently erases the user's plaintext asks —
    including any local-compression summary the agent already produced, which previously vanished here
    because it carries ``role="assistant"``, not ``"user"`` (#90975).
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
    elided_summaries = dropped_summaries = 0

    def _retain_summary(text: Optional[str], retained_item: dict[str, Any], content: Any) -> None:
        """Elide only the newest handoff that cannot fit whole, preserving prefix and end marker.

        An unsafe drop lets the next newest try. Once any summary is retained
        (whole or elided), older oversized summaries are dropped (#177870, #131788, #90975).
        Sources pass None because their synthesized messages always carry strings.
        """
        nonlocal summary_remaining, elided_summaries, dropped_summaries
        if not text or summary_remaining <= 0 or text in seen_summary_texts:
            return
        cost = _approx_tokens(text)
        if cost > summary_remaining:
            if seen_summary_texts:
                return
            if isinstance(content, list):
                # A rewrite cannot preserve part boundaries or stale annotations.
                if (len(content) != 1 or not isinstance(content[0], dict)
                        or content[0].get("type") not in ("input_text", "output_text")
                        or not isinstance(content[0].get("text"), str)):
                    dropped_summaries += 1
                    return
                text = content[0]["text"]  # Preserve whitespace in a live request.
            elided = _elide_summary_to_budget(text, summary_remaining)
            if elided is None:
                dropped_summaries += 1
                return
            replacement = [{"type": content[0]["type"], "text": elided}] if isinstance(content, list) else elided
            retained_item = {**retained_item, "content": replacement}
            elided_summaries += 1
            cost = summary_remaining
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
                             "content": text}, content=None)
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
            _retain_summary(text, item, item.get("content"))
        elif user_remaining > 0:
            content = item.get("content")
            parts_cost = _input_text_parts_cost(content)
            cost = parts_cost if parts_cost is not None else _approx_tokens(text)
            if cost <= user_remaining:
                retained_reversed.append(item)
                user_remaining -= cost
            else:
                if isinstance(content, str):
                    head = _text_within_budget(content, user_remaining, tail=item is brief)
                    keep = bool(head.strip())
                elif parts_cost is not None:
                    head = _truncate_input_text_parts(content, user_remaining, tail=item is brief)
                    keep = any(part["text"].strip() for part in head)
                else:
                    keep = False
                if keep:
                    retained_reversed.append({**item, "content": head})
                # A non-truncatable boundary (e.g. text + image) must not let
                # an older completed ask replace the newer oversized ask.
                user_remaining = 0

    result = items[first_cp : last_cp + 1] + list(reversed(retained_reversed)) + items[last_cp + 1 :]
    if elided_summaries or dropped_summaries:
        logger.info("Native checkpoint retention: elided %d oversized, dropped %d unsafe",
                    elided_summaries, dropped_summaries)
    logger.debug("Pruned pre-checkpoint items: %d input -> %d retained (user_rem=%d, summary_rem=%d, elided=%d)",
                 len(items), len(result), user_remaining, summary_remaining, elided_summaries)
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

# --- Manual ``/compress`` via Responses ``compaction_trigger`` -------------------------------------------
# Automatic compaction on official Codex OAuth already rides ``context_management`` on normal turns, keeping
# the full plaintext transcript locally and rebuilding the wire around the newest ``type == "compaction"``
# checkpoint. Manual ``/compress`` preserves that invariant: send the active history with a terminal
# ``{"type": "compaction_trigger"}`` item, attach the stamped opaque checkpoint to the newest assistant row
# (preserving every plaintext message so model switches, fallbacks, or disabled replay never lose history),
# and run inside ``_run_summary_dispatch``'s attempt lifecycle. Any non-cancel failure falls back to the
# local summarizer.

NATIVE_COMPACTION_CHECKPOINT_NOTICE = (
    "[Context compacted natively by the Responses API — encrypted compaction checkpoint attached.]"
)


def _checkpoint_payloads(messages: list[dict[str, Any]]) -> set[str]:
    payloads: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        items = msg.get("codex_reasoning_items")
        if not isinstance(items, list):
            continue
        for item in items:
            if is_usable_checkpoint(item):
                payloads.add(item["encrypted_content"])
    return payloads


def has_new_native_compaction_checkpoint(
    original_messages: list[dict[str, Any]], compressed: list[dict[str, Any]],
) -> bool:
    """True when ``compressed`` carries a newly attached ``compaction`` checkpoint not already in
    ``original_messages``. Stateless so no side-channel flag on the compressor can leak across
    cancelled, superseded, or store-less attempts."""
    new_payloads = _checkpoint_payloads(compressed)
    return bool(new_payloads) and bool(new_payloads - _checkpoint_payloads(original_messages))


def _resolve_native_manual_route(
    agent: Any, *, force: bool, focus_topic: Optional[str],
) -> Optional[tuple[bool, bool, Any, list]]:
    """Return ``(is_codex_backend, is_xai_responses, endpoint, context_management)`` when manual
    ``/compress`` should try native ``compaction_trigger``, else ``None``."""
    if not force or (focus_topic or "").strip():
        return None
    if getattr(agent, "api_mode", None) != "codex_responses":
        return None
    if not bool(getattr(agent, "_codex_reasoning_replay_enabled", True)):
        return None
    from agent.context_compressor import ContextCompressor

    if not isinstance(getattr(agent, "context_compressor", None), ContextCompressor):
        return None
    client = getattr(agent, "client", None)
    responses_api = getattr(client, "responses", None)
    if not callable(getattr(responses_api, "create", None)):
        return None
    from agent.codex_responses_adapter import classify_responses_route

    is_codex_backend, is_xai_responses, endpoint = classify_responses_route(agent)
    context_management = native_compaction_context_management(
        agent, is_codex_backend=is_codex_backend, is_xai_responses=is_xai_responses, endpoint=endpoint,
    )
    if not context_management:
        return None
    return is_codex_backend, is_xai_responses, endpoint, context_management


def _extract_compaction_items(
    final_response: Any, *, issuer_kind: str, issuer_model: Optional[str],
) -> list[dict[str, Any]]:
    """Extract and provenance-stamp ``type == "compaction"`` items from a completed Responses object."""
    status = str(getattr(final_response, "status", "") or "").strip().lower()
    if status != "completed":
        return []
    output = getattr(final_response, "output", None)
    if not isinstance(output, list) or not output:
        return []
    from agent.codex_responses_adapter import _normalize_codex_response

    normalized_msg, _ = _normalize_codex_response(
        final_response, issuer_kind=issuer_kind, issuer_model=issuer_model, recover_leaked_tool_call=False,
    )
    raw_items = getattr(normalized_msg, "codex_reasoning_items", None)
    if not isinstance(raw_items, list):
        return []
    return [item for item in raw_items if is_usable_checkpoint(item)]


def _build_compacted_messages(
    messages: list[dict[str, Any]], compaction_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve plaintext history and attach the new checkpoint to the newest assistant row."""
    from agent.context_compressor import (
        _fresh_compaction_message_copy,
        _last_assistant_index,
        drop_shadowed_checkpoints,
    )

    compacted = [_fresh_compaction_message_copy(m) if isinstance(m, dict) else m for m in messages]
    carrier_idx = _last_assistant_index(compacted)
    if carrier_idx >= 0:
        existing = compacted[carrier_idx].get("codex_reasoning_items")
        kept_non_cp = [
            item for item in (existing if isinstance(existing, list) else [])
            if not _is_compaction_item(item)
        ]
        compacted[carrier_idx]["codex_reasoning_items"] = list(compaction_items) + kept_non_cp
    else:
        compacted.append({
            "role": "assistant",
            "content": NATIVE_COMPACTION_CHECKPOINT_NOTICE,
            "codex_reasoning_items": list(compaction_items),
        })
    drop_shadowed_checkpoints(compacted)
    return compacted


def try_native_manual_compaction(
    agent: Any,
    messages: list[dict[str, Any]],
    *,
    system_message: Optional[str],
    force: bool,
    focus_topic: Optional[str],
    check_stale: Optional[Callable[[Any], None]] = None,
) -> Optional[list[dict[str, Any]]]:
    """Attempt manual compaction via Responses ``compaction_trigger``; returns checkpointed
    messages or ``None`` to fall back to the local summarizer."""
    if not messages:
        return None

    # Keep heavy runtime imports lazy so importing conversation_compression never pulls
    # Codex/memory/transport modules into minimal bootstrap/updater environments.
    from agent.auxiliary_client import (
        AuxiliaryExplicitCancellation,
        _close_quietly,
        _CodexStreamGuard,
    )

    guard: Optional[_CodexStreamGuard] = None
    done = threading.Event()
    watcher: Optional[threading.Thread] = None
    try:
        route = _resolve_native_manual_route(agent, force=force, focus_topic=focus_topic)
        if route is None:
            return None

        is_codex_backend, is_xai_responses, endpoint, context_management = route
        from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity
        from agent.codex_runtime import _consume_codex_event_stream
        from agent.memory_provider import spawn_context_thread
        from agent.sdk_transform_bypass import bypass_sdk_request_transform
        from agent.transports.codex import ResponsesApiTransport

        sys_prompt = system_message or getattr(agent, "_cached_system_prompt", "") or ""
        api_messages = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + list(messages)
        prepare_fn = getattr(agent, "_prepare_messages_for_non_vision_model", None)
        if callable(prepare_fn):
            api_messages = prepare_fn(api_messages)
        transport = agent._get_transport() if callable(getattr(agent, "_get_transport", None)) else ResponsesApiTransport()
        timeout_fn = getattr(agent, "_resolved_api_call_timeout", None)
        timeout = timeout_fn() if callable(timeout_fn) else None
        cache_scope_id = getattr(agent, "_prompt_cache_scope", None) or getattr(agent, "session_id", None)

        resp_kwargs = transport.build_kwargs(
            model=agent.model,
            messages=api_messages,
            tools=request_tools(agent, getattr(agent, "tools", None)),
            reasoning_config={"enabled": True, "effort": "low"},
            session_id=getattr(agent, "session_id", None),
            cache_scope_id=cache_scope_id,
            base_url=getattr(agent, "base_url", None),
            timeout=timeout,
            provider=getattr(agent, "provider", None),
            is_codex_backend=is_codex_backend,
            is_xai_responses=is_xai_responses,
            replay_encrypted_reasoning=True,
            context_management=context_management,
        )
        resp_kwargs.pop("context_management", None)
        input_items = list(resp_kwargs.get("input") or [])
        input_items.append({"type": "compaction_trigger"})
        resp_kwargs["input"] = input_items

        issuer_kind = _classify_responses_issuer(
            is_xai_responses=is_xai_responses,
            is_codex_backend=is_codex_backend,
            base_url=getattr(agent, "base_url", None),
            endpoint=endpoint,
        )
        issuer_model = _wire_model_identity(resp_kwargs.get("model") or agent.model)
        total_timeout = float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else None
        # Pass client=None so a timeout closes only this attempt's stream, never agent.client.
        guard = _CodexStreamGuard(None, total_timeout)
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()

        def _watch_cancel() -> None:
            while not done.wait(0.05):
                if guard is not None and guard.cancel_requested():
                    guard.close_attempt_stream("cancelled native manual compaction stream close failed")
                    return

        watcher = spawn_context_thread(_watch_cancel, name="native-manual-compaction-cancel", daemon=True)
        watcher.start()
        guard.start()
        stream_kwargs = bypass_sdk_request_transform({**resp_kwargs, "stream": True})
        event_stream = agent.client.responses.create(**stream_kwargs)
        guard.adopt_stream(event_stream)
        if guard.cancel_requested():
            guard.close_attempt_stream("late cancelled native manual compaction stream close failed")
            raise AuxiliaryExplicitCancellation()
        saw_completed = False

        def _on_event(ev: Any) -> None:
            nonlocal saw_completed
            ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else None)
            if ev_type == "response.completed":
                saw_completed = True
            if guard is not None:
                guard.on_event(ev)

        try:
            if hasattr(event_stream, "output"):
                final_response = event_stream
                saw_completed = True
            else:
                final_response = _consume_codex_event_stream(
                    event_stream, model=str(issuer_model or agent.model), on_event=_on_event,
                )
        finally:
            guard.release_stream(event_stream)
            _close_quietly(event_stream, "native manual compaction stream close failed")
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()
        if not saw_completed:
            logger.warning(
                "Native manual compaction stream ended before response.completed; falling back to local summarizer",
            )
            return None
        compaction_items = _extract_compaction_items(
            final_response, issuer_kind=issuer_kind, issuer_model=issuer_model,
        )
        if not compaction_items:
            logger.warning(
                "Native manual compaction via compaction_trigger returned no checkpoint item; falling back to local summarizer",
            )
            return None

        compacted = _build_compacted_messages(messages, compaction_items)
        compressor = agent.context_compressor
        if callable(check_stale):
            check_stale(compressor)
        compressor._last_compression_made_progress = True
        compressor._last_compress_aborted = False
        compressor._last_compress_refused_would_grow = False
        compressor._last_summary_fallback_used = False
        compressor._last_feasibility_skip = False
        compressor._last_summary_error = None
        compressor.note_native_compaction_checkpoint()
        logger.info(
            "Native manual compaction succeeded via compaction_trigger: %d messages with %d checkpoint item(s)",
            len(compacted), len(compaction_items),
        )
        return compacted
    except AuxiliaryExplicitCancellation:
        raise
    except Exception as exc:
        if guard is not None and guard.cancel_requested():
            raise AuxiliaryExplicitCancellation() from exc
        logger.warning(
            "Native manual compaction via compaction_trigger failed (%s: %s); falling back to local summarizer",
            type(exc).__name__, exc, exc_info=True,
        )
        return None
    finally:
        done.set()
        if guard is not None:
            guard.finish()
        if watcher is not None:
            watcher.join(timeout=0.5)


def wrap_compress_with_native_manual(
    agent: Any,
    compress_fn: Callable[..., Any],
    *,
    system_message: Optional[str],
    force: bool,
    focus_topic: Optional[str],
    check_stale: Optional[Callable[[Any], None]] = None,
) -> Callable[..., Any]:
    """Wrap ``compress_fn`` so native ``compaction_trigger`` runs first inside ``_run_summary_dispatch``."""
    if not force or (focus_topic or "").strip():
        return compress_fn

    def _dispatch(msgs: list[dict[str, Any]], **kw: Any) -> Any:
        compacted = try_native_manual_compaction(
            agent, msgs, system_message=system_message, force=force, focus_topic=focus_topic,
            check_stale=check_stale,
        )
        if compacted is not None:
            return compacted
        return compress_fn(msgs, **kw)

    return _dispatch
