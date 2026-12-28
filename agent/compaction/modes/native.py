"""Native OpenAI Responses server-side compaction on supported OpenAI routes.

``context_management=[{"type": "compaction", "compact_threshold": N}]`` makes the server
summarize older context into an opaque ``compaction`` item once the input crosses N tokens.
Official Codex OAuth tries every model by default. The direct OpenAI API
remains opt-in and limited to gpt-5.6. The local compressor stays armed as fallback
(native threshold clamped below the local trigger); compaction items
ride the ``codex_reasoning_items`` sidecar. Manual ``/compress`` uses the same gate to send a
``compaction_trigger`` item (see the section after the rejection check). Codex app-server compaction (the
route ``compress_context`` takes for Codex-owned threads) closes the module.

Only the standard library is imported at module level: every first-party dependency is imported inside the
function that uses it, so a process that outlived ``hermes update`` can load this module through an old path's
shim beside older cached copies of those owners.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import sys
import threading
from typing import Any, Callable, Dict, List, Literal, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
# Codex app-server compaction logs under the facade's logger name so log consumers keep one source.
_codex_logger = logging.getLogger("agent.compaction.conversation_compression")

# Names releases imported through ``agent.native_compaction`` / ``agent.compaction.native_compaction``
# that this module only re-exports from their owner; resolved on first read (``__getattr__``).
_REEXPORTS = {
    "has_compaction_checkpoint": ("session_rules.checkpoints", "has_compaction_checkpoint"),
    "is_usable_checkpoint": ("session_rules.checkpoints", "is_usable_checkpoint"),
    "_is_compaction_item": ("session_rules.checkpoints", "is_compaction_item"),
}


def __getattr__(name: str) -> Any:
    owner = _REEXPORTS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return vars(importlib.import_module(owner[0]))[owner[1]]


# Native compaction fires this far below the local trigger so the server gets the first shot.
LOCAL_TRIGGER_SAFETY_MARGIN = 8_192
# Fallback when automatic mode has no local trigger to follow.
DEFAULT_COMPACT_THRESHOLD = 200_000
NativeCompactionMode = bool | Literal["auto"]


def native_compaction_settings(cfg: dict[str, Any]) -> tuple[NativeCompactionMode, Optional[int]]:
    """Parse the compression section identically at startup and on live reload."""
    from utils import is_truthy_value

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
    from utils import is_truthy_value

    mode, threshold = native_compaction_settings(compression)
    agent.compression_enabled = str(compression.get("enabled", True)).lower() in {"true", "1", "yes"}
    agent.compression_checkpoint_required = is_truthy_value(compression.get("checkpoint_required"))
    agent.codex_responses_native_compaction = mode
    agent.codex_responses_compact_threshold = threshold


def is_codex_compaction_route(agent: Any) -> bool:
    """Only the official subscription Responses route participates in automatic opt-in."""
    from agent.codex_headers import is_official_codex_base_url

    return (
        getattr(agent, "api_mode", None) == "codex_responses"
        and (getattr(agent, "provider", None) or "").strip().lower() == "openai-codex"
        and is_official_codex_base_url(getattr(agent, "base_url", None) or "")
    )


def native_compaction_enabled(agent: Any) -> bool:
    """Whether config asks for server-side compaction on the live destination (model switches and
    fallbacks included); ``agent.compaction.route_plan.native_api_requested`` decides."""
    from agent.compaction.route_plan import native_api_requested

    return native_api_requested(
        getattr(agent, "codex_responses_native_compaction", False),
        rejected=getattr(agent, "_native_compaction_rejected", False) is True,
        codex_route=lambda: is_codex_compaction_route(agent),
    )


def is_native_compaction_model(
    model: Optional[str], *, provider: Optional[str] = None, base_url: Optional[str] = None,
) -> bool:
    """Decide whether to request compaction, not whether the model will emit a checkpoint."""
    model = (model or "").strip()
    if not model:
        return False
    if (provider or "").strip().lower() == "openai-codex":
        from agent.codex_headers import is_official_codex_base_url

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


def _prior_owned(name: str, kind: type) -> Any:
    """``name`` from the first pre-update copy of this module that really owns it, else None.

    A process that loaded an older path before ``hermes update`` keeps that module object; a shim that
    is still executing is in ``sys.modules`` too but owns nothing yet, so it is skipped.
    """
    for old in ("agent.compaction.native_compaction", "agent.native_compaction"):
        prior = sys.modules.get(old)
        value = prior.__dict__.get(name) if prior is not None else None
        if isinstance(value, kind):
            return value
    return None


# Once per process, across an in-place update too.
_checkpoint_suppression_logged = bool(_prior_owned("_checkpoint_suppression_logged", bool))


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
    from agent.compaction.route_plan import route_plan_for_agent

    capabilities = getattr(agent, "runtime_capabilities", None)
    if isinstance(capabilities, dict) and not capabilities.get("native_compaction", False):
        return None
    # The route plan owns eligibility: compression.enabled: false disables ALL automatic compaction,
    # native included, and checkpoint_required keeps the checkpoint-aware compressor authoritative
    # (server-side compaction is a lossy boundary no pre-compress checkpoint can precede).
    plan = route_plan_for_agent(agent)
    if plan.strategy != "native_api":
        if plan.native_requested and plan.strategy == "local":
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

    threshold = resolve_compact_threshold(getattr(agent, "codex_responses_compact_threshold", None),
                                          plan.threshold_tokens)
    return [{"type": "compaction", "compact_threshold": threshold}]


# Retention budgets for plaintext user messages / local summaries carried across a native
# compaction boundary.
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


def _is_summary_item(message: Any) -> bool:
    """Canonical provenance check. Deliberately NOT a second heuristic (no underscore-key scan,
    no ad-hoc headings) — either could promote adversarial content to durable history."""
    from session_rules.turns import is_compaction_summary_message

    return is_compaction_summary_message(message)


def _delegated_brief(rows: list[dict[str, Any]], sources: list[Any]) -> Optional[dict[str, Any]]:
    """The contract and goal end the brief. Prefill examples can precede it."""
    from agent.delegation_context import is_delegated_child_context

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
    replay_budget: Any = None, typed_text_only: bool = False,
) -> list[dict[str, Any]]:
    """Move retained context behind the newest usable checkpoint run.

    Transport plans reserve the post-run payload and protect complete live rows.
    Read handoffs from source rows, not lossy converted items. The unbudgeted
    user-only helper retains its historical boundary truncation semantics.
    """
    if not isinstance(items, list) or not items:
        return items
    from agent.compaction import replay
    from session_rules.checkpoints import is_usable_checkpoint

    last_cp = max((i for i, item in enumerate(items) if is_usable_checkpoint(item)), default=None)
    if last_cp is None:
        return items
    first_cp = last_cp
    while first_cp > 0 and is_usable_checkpoint(items[first_cp - 1]):
        first_cp -= 1

    pre = items[:first_cp]
    has_sources = isinstance(item_sources, list) and len(item_sources) == len(items)
    sources = [source if isinstance(source, dict) else item for item, source in zip(items, item_sources)] if has_sources else items
    if enable_summary_retention and (replay_budget or any(replay.carrier(row) for row in sources[:last_cp + 1])):
        budget = replay_budget or replay.ReplayBudget(128_000, retained_summary_token_budget, retained_user_token_budget, typed_text_only)
        return replay.project(items, sources, first_cp, last_cp, budget, check_action=replay_budget is not None)
    brief = _delegated_brief(pre, sources[:first_cp])
    retained_reversed: list[dict[str, Any]] = []
    user_remaining = max(0, int(retained_user_token_budget))
    for item in reversed(pre):
        if not isinstance(item, dict) or item.get("type", "message") != "message" or item.get("role") != "user":
            continue
        text = _extract_item_text(item)
        if text is None:
            if not _has_retainable_image_content(item):
                continue
            text = ""
        if user_remaining > 0:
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
    return result


# ``agent.codex_responses_adapter._TIMING_ITEM_TYPES`` (a test pins the two equal), for adapters older than it.
_TIMING_ITEM_TYPES = frozenset({"reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output"})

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
    from agent import codex_responses_adapter
    from session_rules.checkpoints import has_compaction_checkpoint, is_compaction_item as _is_compaction_item

    # A process from before v1.0.6 holds an adapter without the timing types; the shim still routes its
    # turn_truncation here, so fall back to the same set instead of raising ImportError mid-turn.
    timing_types = vars(codex_responses_adapter).get("_TIMING_ITEM_TYPES", _TIMING_ITEM_TYPES)
    prior = prior_items if isinstance(prior_items, list) else []
    new_list = list(new_items) if isinstance(new_items, list) else []
    keep_checkpoints = not has_compaction_checkpoint(new_list)
    new_ids = {item.get("id") for item in new_list if isinstance(item, dict) and item.get("id")}
    kept = [item for item in prior if (keep_checkpoints and _is_compaction_item(item)) or (
        isinstance(item, dict) and item.get("type") in timing_types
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
    from session_rules.checkpoints import is_usable_checkpoint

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
    from session_rules.checkpoints import is_usable_checkpoint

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
    from session_rules.checkpoints import is_compaction_item as _is_compaction_item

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


def _run_compaction_trigger(agent, resp_kwargs, issuer_kind, issuer_model, timeout, *, strict=False):
    """Consume only a completed checkpoint; no tool or model-reply dispatch."""
    from agent.codex_runtime import _consume_codex_event_stream
    from agent.memory_provider import spawn_context_thread
    from agent.sdk_transform_bypass import bypass_sdk_request_transform
    from agent.auxiliary_client import (
        AuxiliaryExplicitCancellation,
        _close_quietly,
        _CodexStreamGuard,
    )

    guard: Optional[_CodexStreamGuard] = None
    done = threading.Event()
    watcher: Optional[threading.Thread] = None
    try:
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
        client = agent.client.with_options(max_retries=0) if strict else agent.client
        event_stream = client.responses.create(**stream_kwargs)
        guard.adopt_stream(event_stream)
        if guard.cancel_requested():
            guard.close_attempt_stream("late cancelled native manual compaction stream close failed")
            raise AuxiliaryExplicitCancellation()
        saw_completed = False
        terminal = None

        def _on_event(ev: Any) -> None:
            nonlocal saw_completed, terminal
            ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else None)
            if ev_type == "response.completed":
                saw_completed = True
                terminal = getattr(ev, "response", None)
            if guard is not None:
                guard.on_event(ev)

        try:
            if hasattr(event_stream, "output"):
                final_response = terminal = event_stream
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
        if strict and guard.timed_out.is_set():
            return None
        if strict:
            from agent.codex_responses_adapter import _wire_model_identity

            # The stream assembler supplies the requested model. Verify the
            # issuer against the actual terminal frame, not that default.
            if (_wire_model_identity(getattr(terminal, "model", None)) != issuer_model
                    or getattr(terminal, "status", None) != "completed"
                    or any(getattr(item, "type", None) != "compaction" for item in final_response.output)):
                return None
        return _extract_compaction_items(final_response, issuer_kind=issuer_kind, issuer_model=issuer_model)
    except Exception as exc:
        if guard is not None and guard.cancel_requested():
            raise AuxiliaryExplicitCancellation() from exc
        raise
    finally:
        done.set()
        if guard is not None:
            guard.finish()
        if watcher is not None:
            watcher.join(timeout=0.5)


def _prefix_wire(agent, rows, system, route, *, trigger):
    from agent.fast_mode import effective_request_overrides
    from agent.message_sanitization import sanitize_outbound_kwargs
    from agent.transports.codex import ResponsesApiTransport
    from agent.turn_context import substitute_api_content
    from agent.turn_surface_tools import request_tools

    # Never change the main decoder's issuer/alias state on a failed attempt.
    transport = ResponsesApiTransport()
    messages = [dict(row) for row in rows]
    for row in messages:
        substitute_api_content(row)
    is_codex, xai, endpoint, management = route
    kwargs = transport.build_kwargs(
        model=agent.model, messages=messages, instructions=system or agent._cached_system_prompt or "",
        tools=None if trigger else request_tools(agent, agent.tools),
        session_id=agent.session_id, cache_scope_id=getattr(agent, "_prompt_cache_scope", None),
        base_url=agent.base_url, provider=agent.provider, timeout=agent._resolved_api_call_timeout(),
        context_length=agent.context_compressor.context_length, max_tokens=agent.max_tokens,
        is_codex_backend=is_codex, is_xai_responses=xai, context_management=management,
        replay_encrypted_reasoning=True, request_overrides={} if trigger else effective_request_overrides(agent),
    )
    sanitize_outbound_kwargs(agent, kwargs)
    wire = transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=is_codex,
                                      drop_replay_item_ids=not endpoint.replay_item_ids)
    if trigger:
        for key in ("context_management", "tools", "tool_choice", "parallel_tool_calls"):
            wire.pop(key, None)
        wire["input"].append({"type": "compaction_trigger"})
    return wire


def responses_prefix_adapter(agent, system):
    from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity
    from agent.compaction.turn.provider import PrefixAdapter
    from agent.compaction.turn.replay import original_rows
    from agent.fast_mode import effective_request_overrides

    route = _resolve_native_manual_route(agent, force=True, focus_topic=None)
    if route is None:
        return None
    is_codex, xai, endpoint, management = route
    issuer = _classify_responses_issuer(is_xai_responses=xai, is_codex_backend=is_codex,
                                        base_url=agent.base_url, endpoint=endpoint)
    model = _wire_model_identity(agent.model)
    overrides = effective_request_overrides(agent) or {}
    for layer in (overrides, overrides.get("extra_body") or {}):
        if (layer.get("model", model) != model or "input" in layer or "context_management" in layer
                or "previous_response_id" in layer or "conversation" in layer):
            return None

    def build(rows, trigger):
        return _prefix_wire(agent, rows, system, route, trigger=trigger)

    def compact(prefix, wire):
        items = _run_compaction_trigger(agent, wire, issuer, model, agent._resolved_api_call_timeout(), strict=True)
        if not items:
            return None
        replacement = _build_compacted_messages(prefix, items)
        return replacement if has_new_native_compaction_checkpoint(prefix, replacement) else None

    def verifies(replacement, body):
        expected = _checkpoint_payloads(replacement)
        return (body.get("model") == model and body.get("context_management") == management
                and bool(expected) and expected == {item.get("encrypted_content") for item in body["input"]
                                               if item.get("type") == "compaction"})

    reserve = agent.context_compressor.context_length // 4

    def wire_reserve(wire):
        from agent.model_metadata import estimate_tokens_rough

        # Opaque blobs have no known plaintext price. Keep ReplayBudget's
        # allowance, but also bound the actual bytes we would send.
        opaque = sum(estimate_tokens_rough(item["encrypted_content"])
                     for item in wire["input"] if item.get("encrypted_content"))
        return max(reserve, opaque) if opaque else 0

    return PrefixAdapter(build, compact, verifies, original_rows, reserve, wire_reserve)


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

    from agent.auxiliary_client import AuxiliaryExplicitCancellation

    try:
        route = _resolve_native_manual_route(agent, force=force, focus_topic=focus_topic)
        if route is None:
            return None

        is_codex_backend, is_xai_responses, endpoint, context_management = route
        from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity
        from agent.transports.codex import ResponsesApiTransport
        from agent.turn_surface_tools import request_tools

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
        compaction_items = _run_compaction_trigger(agent, resp_kwargs, issuer_kind, issuer_model, timeout)
        if not compaction_items:
            logger.warning(
                "Native manual compaction via compaction_trigger returned no checkpoint item; falling back to local summarizer",
            )
            return None

        compacted = _build_compacted_messages(messages, compaction_items)
        compressor = agent.context_compressor
        if callable(check_stale):
            check_stale(compressor)
        from agent.compaction.turn.provider import mark_checkpoint

        mark_checkpoint(compressor)
        logger.info(
            "Native manual compaction succeeded via compaction_trigger: %d messages with %d checkpoint item(s)",
            len(compacted), len(compaction_items),
        )
        return compacted
    except AuxiliaryExplicitCancellation:
        raise
    except Exception as exc:
        logger.warning(
            "Native manual compaction via compaction_trigger failed (%s: %s); falling back to local summarizer",
            type(exc).__name__, exc, exc_info=True,
        )
        return None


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


# --- Codex app-server compaction ---------------------------------------------------------------------------
# The route ``compress_context`` takes for Codex-owned threads. ``agent.compaction.conversation_compression`` imports it at
# module level, so nothing here imports the facade at module level (import cycle): its shared helpers are
# imported inside the functions that use them.


def _codex_compaction_cooldown_remaining(agent: Any) -> float:
    """Seconds left on this session's compaction-failure cooldown (0 = clear)."""
    compressor = getattr(agent, "context_compressor", None)
    getter = getattr(compressor, "get_active_compression_failure_cooldown", None)
    if not callable(getter):
        return 0.0
    try:
        state = getter(refresh=True)
    except Exception:
        _codex_logger.debug("codex compaction cooldown lookup failed", exc_info=True)
        return 0.0
    try:
        return max(0.0, float(state.get("remaining_seconds") or 0.0)) if state else 0.0
    except (TypeError, ValueError):
        return 0.0


def _record_codex_compaction_failure(agent: Any, error: str) -> None:
    """Arm the shared compression-failure cooldown after a failed codex compaction.
    The codex path returns the transcript unchanged, so without a cooldown the still-over-threshold session
    would retry every turn."""
    from agent.context_compressor import _SUMMARY_FAILURE_COOLDOWN_SECONDS
    from agent.compaction.conversation_compression import _swallow
    compressor = getattr(agent, "context_compressor", None)
    recorder = getattr(compressor, "_record_compression_failure_cooldown", None)
    if not callable(recorder):
        return
    with _swallow('codex compaction cooldown persist failed', exc_info=True):
        recorder(_SUMMARY_FAILURE_COOLDOWN_SECONDS, error)


def _compress_context_via_codex_app_server(
    agent: Any, messages: list, system_message: Optional[str], *, approx_tokens: Optional[int] = None,
    task_id: str = "default", force: bool = False, started_at: float, attempt_seed: dict[str, Any],
) -> tuple[list, str]:
    """Route compaction to Codex app-server for Codex-owned threads.
    Rewriting the local transcript would not shrink the Codex thread, so Codex compacts its own thread and
    Hermes' transcript is left unchanged. Every exit, raising ones included, logs one attempt record."""
    from agent.compaction.ui.telemetry import _emit_bypassed_attempt_telemetry
    from agent.compaction.conversation_compression import (
        COMPACTION_STATUS, _CompressionActivityHeartbeat, _emit_compaction_done, _existing_system_prompt,
        _reset_read_dedup_caches, _swallow,
    )
    from agent.session_activity import compaction_persists_session_activity

    def _record(commit_status: str, failure_class: Optional[str], method: str = "none") -> None:
        _emit_bypassed_attempt_telemetry(
            agent, started_at, commit_status=commit_status, failure_class=failure_class, approx_tokens=approx_tokens,
            route="codex_app_server", method=method, attempt_seed=attempt_seed,
        )

    _sid = getattr(agent, "session_id", None) or "none"
    _tokens = f"{approx_tokens:,}" if approx_tokens else "unknown"
    from agent.compaction.route_plan import codex_app_server_mode

    auto_mode = codex_app_server_mode(getattr(agent, "codex_app_server_auto_compaction", "native"))
    skip_reason: Optional[str] = None
    skip_status, skip_class = "", None
    if not force and auto_mode != "hermes":
        skip_reason, skip_status, skip_class = f"mode={auto_mode} force=false", "skipped", f"codex_auto_{auto_mode}"
    elif not force:
        # Automatic entrypoints honor the compressor-owned cooldown: a recent compaction
        # failed, and retrying every turn is what thrashes.
        _cooldown_remaining = _codex_compaction_cooldown_remaining(agent)
        if _cooldown_remaining > 0:
            skip_reason = f"failure cooldown active for {_cooldown_remaining:.0f}s"
            skip_status, skip_class = "blocked", "blocked:cooldown"
    codex_session = getattr(agent, "_codex_session", None)
    if skip_reason is None and codex_session is None:
        skip_reason, skip_status, skip_class = "no active codex thread", "skipped", "codex_no_thread"
    if skip_reason is not None or codex_session is None:
        _codex_logger.info(
            "codex app-server compaction skipped: %s (session=%s messages=%d tokens=~%s)", skip_reason, _sid,
            len(messages), _tokens,
        )
        _record(skip_status, skip_class)
        return messages, _existing_system_prompt(agent, system_message)
    _codex_logger.info("codex app-server compaction started: session=%s messages=%d tokens=~%s", _sid, len(messages), _tokens)
    with contextlib.suppress(Exception):
        agent._emit_status(COMPACTION_STATUS)
    _activity_heartbeat = _CompressionActivityHeartbeat(
        agent, emit_client_status=True,
        persist_activity=compaction_persists_session_activity(agent, attempt_seed.get("trigger_source")),
    ).start()
    try:
        result = codex_session.compact_thread()
    except BaseException as exc:
        _activity_heartbeat.stop("context compression failed")
        # Same class shape as the Hermes route's raising exits; the caller still gets the original error.
        _record("aborted", f"exception:{type(exc).__name__}")
        raise
    failed = bool(getattr(result, "interrupted", False) or getattr(result, "error", None))
    _activity_heartbeat.stop("context compression failed" if failed else "context compression completed")
    if getattr(result, "should_retire", False):
        from agent.codex_runtime import _close_codex_session
        _close_codex_session(agent)
    if failed:
        with contextlib.suppress(Exception):
            agent._emit_warning(f"⚠ Codex app-server compaction failed: {result.error}")
        # The transcript is returned unchanged, so the session is still over
        # threshold. Without a brake the next turn retries immediately.
        _record_codex_compaction_failure(agent, str(getattr(result, "error", None) or "compaction interrupted"))
        _record("failed", "codex_compaction_failed")
        return messages, _existing_system_prompt(agent, system_message)
    with _swallow('codex compaction bookkeeping failed', exc_info=True):
        from agent.codex_runtime import _record_codex_app_server_compaction, _record_codex_app_server_usage
        _record_codex_app_server_compaction(agent, result, approx_tokens=approx_tokens, force=True)
        # A compact-only turn sampled no request on the compacted thread: its reading is the old history's
        # price or codex's post-install estimate (inputTokens=0). Account it, but leave the verdict to the
        # next real turn; minimal test engines may lack update_from_response.
        if hasattr(agent.context_compressor, "update_from_response"):
            _record_codex_app_server_usage(agent, result, messages=messages, adjudicate=False)
    _reset_read_dedup_caches(task_id, session_id=agent.session_id or "")
    _codex_logger.info(
        "codex app-server compaction done: session=%s thread=%s turn=%s", _sid,
        getattr(result, "thread_id", None) or "", getattr(result, "turn_id", None) or "",
    )
    existing_prompt = _existing_system_prompt(agent, system_message)
    _record("committed", None, method="provider")
    # Terminal edge only on success — failure/interrupt paths above return
    # without it, matching the main compress_context() gating.
    _emit_compaction_done(agent)
    return messages, existing_prompt
