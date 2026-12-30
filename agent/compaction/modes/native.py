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
import hashlib
import importlib
import json
import logging
import sys
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, Optional, Protocol, runtime_checkable
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from agent.transports.codex_app_server_session import TurnResult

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
_Rows = list[dict[str, Any]]  # chat rows, or the Responses items they become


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
        agent.api_mode == "codex_responses"
        and (agent.provider or "").strip().lower() == "openai-codex"
        and is_official_codex_base_url(agent.base_url or "")
    )


@runtime_checkable
class NativeCompactionHost(Protocol):
    """The configured native-compaction mode and this route's rejection verdict, which a local agent carries
    (agent init sets the mode; ``CompactionHostDefaults`` declares the verdict). A host without them (a
    gateway-backed agent the route plan also sizes) never asks for native compaction."""

    codex_responses_native_compaction: NativeCompactionMode
    _native_compaction_rejected: bool


def native_compaction_enabled(agent: Any) -> bool:
    """Whether config asks for server-side compaction on the live destination (model switches and
    fallbacks included); ``agent.compaction.route_plan.native_api_requested`` decides."""
    from agent.compaction.route_plan import native_api_requested

    if not isinstance(agent, NativeCompactionHost):
        return False
    return native_api_requested(
        agent.codex_responses_native_compaction,
        rejected=agent._native_compaction_rejected is True,
        codex_route=lambda: is_codex_compaction_route(agent),
    )


def _explicit_threshold(agent: Any) -> Optional[int]:
    """A valid ``compression.codex_responses_compact_threshold``: the server then compacts by it, on its own."""
    return _positive_int(agent.codex_responses_compact_threshold, reject=(bool, float))


def asks_for_checkpoint(agent: Any) -> bool:
    """Hermes asks for the checkpoint itself at its own trigger, so it can also ask ahead of it: the official
    Codex subscription without an explicit server threshold."""
    from agent.compaction.host_views import agent_api_mode

    return isinstance(agent, NativeCompactionHost) and agent_api_mode(agent) == "codex_responses" and (
        is_codex_compaction_route(agent) and _explicit_threshold(agent) is None)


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
    """The explicit native threshold, clamped so native compaction fires before the local trigger; without a valid
    one, the local trigger minus the safety margin. Booleans are never thresholds."""
    configured = _positive_int(configured_threshold, reject=(bool, float))
    local = _positive_int(local_trigger_tokens)
    if local is None:
        return configured or DEFAULT_COMPACT_THRESHOLD
    margin = LOCAL_TRIGGER_SAFETY_MARGIN
    upper = max(1_024, local - margin if local > margin else int(local * 0.8))
    return upper if configured is None else max(1_024, min(configured, upper))


def _prior_owned(name: str, kind: type) -> Any:
    """``name`` from the first pre-update copy of this module that really owns it, else None (a shim that is still
    executing is in ``sys.modules`` too but owns nothing yet, so it is skipped)."""
    copies = map(sys.modules.get, ("agent.compaction.native_compaction", "agent.native_compaction"))
    owned = (vars(prior).get(name) for prior in copies if prior is not None)
    return next((value for value in owned if isinstance(value, kind)), None)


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


def _destination_takes_native(agent: Any, *, is_codex_backend: bool, is_xai_responses: bool, endpoint: Any) -> bool:
    """The model and endpoint of this request accept ``context_management``."""
    if is_xai_responses or (endpoint is not None and not endpoint.native_compaction):
        return False
    return is_native_compaction_model(agent.model, provider=agent.provider, base_url=agent.base_url) and bool(
        agent.capabilities.get("openai_native_compaction", False)  # a trusted proxy
        or is_direct_openai_route(agent.base_url, is_codex_backend=is_codex_backend))


def native_compaction_context_management(agent: Any, *, is_codex_backend: bool, is_xai_responses: bool = False,
                                         endpoint: Any = None) -> Optional[_Rows]:
    """The ``context_management`` payload for this request, or None ("do not send"). Checked per request, so a
    route switch or provider rejection takes effect next call. ``endpoint`` is the route's
    ``ResponsesEndpointQuirks``."""
    from agent.compaction.route_plan import route_plan_for_agent

    capabilities = agent.runtime_capabilities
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
    if not _destination_takes_native(
            agent, is_codex_backend=is_codex_backend, is_xai_responses=is_xai_responses, endpoint=endpoint):
        return None
    if is_codex_backend and _explicit_threshold(agent) is None and 0 < plan.threshold_tokens < plan.context_window:
        # Hermes asks for the checkpoint itself at its own trigger (``try_native_manual_compaction``). The server's own
        # trigger stays above it as a net: a checkpoint it writes unasked holds every user message word for word,
        # and the replay adds them again, so each one is larger than the last until every reply compacts.
        threshold = (plan.threshold_tokens + plan.context_window) // 2
    else:
        threshold = resolve_compact_threshold(agent.codex_responses_compact_threshold, plan.threshold_tokens)
    return [{"type": "compaction", "compact_threshold": threshold}]


# Retention budgets for plaintext user messages / local summaries carried across a native
# compaction boundary.
RETAINED_USER_MESSAGE_TOKEN_BUDGET = 64_000
RETAINED_SUMMARY_TOKEN_BUDGET = 32_000
_Span = tuple[int, int, int]  # one injection in a text: start, stop, length of the recall block it ends with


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


def _part_texts(part: Any) -> tuple[Any, ...]:
    if not isinstance(part, dict):
        return (part,)
    meta = part.get("metadata")
    return (part.get("text") or part.get("input_text") or part.get("output_text"),
            meta.get("text") if isinstance(meta, dict) else None)


def _extract_item_text(item: Any) -> Optional[str]:
    """Measurable text from a Responses item (string/multipart/metadata), or None."""
    if not isinstance(item, dict):
        return None
    content = item.get("content")
    if content is None:
        content = item.get("output_text")
    if isinstance(content, list):
        texts = (text for part in content for text in _part_texts(part) if isinstance(text, str))
        content = " ".join(filter(None, map(str.strip, texts)))
    return content if isinstance(content, str) and content.strip() else None


def _plain_text_parts(content: Any) -> Optional[_Rows]:
    """*content* as parts that can be cut: a string, or the adapter-owned text-only ``input_text`` shape."""
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list) and content and all(
        isinstance(part, dict) and part.get("type") == "input_text" and isinstance(part.get("text"), str)
        for part in content
    ):
        return content
    return None


def _truncate_input_text_parts(content: _Rows, budget: int, *, tail: bool) -> _Rows:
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


def _as_control(text: str, spans: list[_Span]) -> str:
    """``text`` with each injection ``[plugin + "\\n\\n"][block]`` written as full injection writes it: ``[block]["\\n\\n" + plugin]``."""
    out, pos = [], 0
    for start, stop, owned in spans:
        segment = text[start:stop]
        out += [text[pos:start], segment[-owned:], segment[-owned - 2:-owned], segment[:-owned - 2]]
        pos = stop
    return "".join(out) + text[pos:]


def _restore_order(control: str, kept: str, spans: list[_Span]) -> Optional[str]:
    """The head ``kept`` of ``control`` emitted in the request's order: the same characters, so the same cost.

    An injection kept whole goes back to ``[plugin + "\\n\\n"][block]``. One the cut reaches after its whole block, with
    ``k`` characters of ``"\\n\\n" + plugin``, becomes ``[plugin[:k - 2] + "\\n\\n"][block]`` (``k < 2``: the ``k``
    separator characters before the block). One cut inside its block keeps the control's own head. ``None`` when
    ``kept`` is not a head of ``control``."""
    if not control.startswith(kept):
        return None
    out, pos = [], 0
    for start, stop, owned in spans:
        after_block = start + owned
        if len(kept) < after_block:
            break
        tail = kept[after_block:stop]  # as much of ``"\\n\\n" + plugin`` as was kept
        out += [kept[pos:start], tail[2:], tail[:2], control[start:after_block]]
        pos = min(stop, len(kept))
    return "".join(out) + kept[pos:]


def _cut_keeping_recall(
    parts: _Rows, budget: int, spans: Optional[list[list[_Span]]],
) -> Optional[_Rows]:
    """``parts`` cut to ``budget`` like the full-injection control, emitted in the request's order.

    The request writes each user row ``[lead][plugin + "\\n\\n"][block]`` (recall last: the newest fence it carries); full
    injection writes ``[lead][block]["\\n\\n" + plugin]``. The item's genuine injections (``spans``, from
    ``memory_context.resolve_recall_spans``) are rewritten as the control, which is cut and its head emitted back in
    the request's order. ``None`` without spans (the caller cuts as before)."""
    if not spans or len(spans) != len(parts) or not any(spans):
        return None
    controls = [{**part, "text": _as_control(part["text"], found)} for part, found in zip(parts, spans)]
    out = []
    for control, kept, found in zip(controls, _truncate_input_text_parts(controls, budget, tail=False), spans):
        text = _restore_order(control["text"], kept["text"], found)
        if text is None:
            return None
        out.append({**kept, "text": text})
    return out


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


def _delegated_brief(rows: _Rows, sources: list[Any]) -> Optional[dict[str, Any]]:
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


@dataclass(slots=True)
class _Retention:
    """What is carried across the checkpoint, offered newest first within the two budgets."""

    users_left: int
    summaries_left: int
    is_summary: Callable[[Any], bool]
    kept: _Rows = field(default_factory=list)
    summary_texts: set[str] = field(default_factory=set)

    def offer(self, item: dict[str, Any], source: Any, *, is_brief: bool) -> None:
        if isinstance(source, dict) and self.is_summary(source):
            self.offer_summary(*_source_summary(source))
        elif item.get("type", "message") != "message":
            return  # typed non-message items never carry role=user or a summary flag
        elif self.is_summary(item):
            self.offer_summary(_extract_item_text(item), item)
        elif item.get("role") == "user" and self.users_left > 0:
            self.offer_user(item, source, is_brief=is_brief)

    def offer_summary(self, text: Optional[str], item: dict[str, Any]) -> None:
        """Retain a summary whole when it fits and is not a duplicate (never sliced)."""
        if not text or not text.strip() or self.summaries_left <= 0 or text in self.summary_texts:
            return
        cost = _approx_tokens(text)
        if cost <= self.summaries_left:
            self.summary_texts.add(text)
            self.kept.append(item)
            self.summaries_left -= cost

    def offer_user(self, item: dict[str, Any], source: Any, *, is_brief: bool) -> None:
        text = _extract_item_text(item)
        if text is None and not _has_retainable_image_content(item):
            return
        parts = _plain_text_parts(item.get("content"))
        cost = _approx_tokens(text or "") if parts is None else sum(_approx_tokens(part["text"]) for part in parts)
        if cost <= self.users_left:
            self.kept.append(item)
            self.users_left -= cost
            return
        if parts is not None:
            head = _cut_user_parts(item["content"], parts, self.users_left, source, is_brief=is_brief)
            if any(part["text"].strip() for part in head):
                self.kept.append({**item, "content": head[0]["text"] if isinstance(item["content"], str) else head})
        # A non-truncatable boundary (e.g. text + image) must not let
        # an older completed ask replace the newer oversized ask.
        self.users_left = 0


def _cut_user_parts(
    content: Any, parts: _Rows, budget: int, source: Any, *, is_brief: bool,
) -> _Rows:
    """The head (delegated brief: tail) of an oversized user row, the recall it genuinely injected kept last."""
    if isinstance(source, dict) and not is_brief:
        from agent.memory_context import owned_recall_spans, resolve_recall_spans

        reserved = _cut_keeping_recall(parts, budget, resolve_recall_spans(content, owned_recall_spans(source)))
        if reserved is not None:
            return reserved
    return _truncate_input_text_parts(parts, budget, tail=is_brief)


def _newest_checkpoint_run(items: _Rows) -> Optional[tuple[int, int]]:
    """``[first, end)`` of the newest contiguous run of usable checkpoints, or None."""
    from session_rules.checkpoints import is_usable_checkpoint

    end = next((i for i in range(len(items), 0, -1) if is_usable_checkpoint(items[i - 1])), None)
    if end is None:
        return None
    first = end - 1
    while first > 0 and is_usable_checkpoint(items[first - 1]):
        first -= 1
    return first, end


def _source_summary(source: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The text of a canonical summary carrier and the message it is retained as."""
    from session_rules.turns import flatten_message_text

    text, role = flatten_message_text(source.get("content")), source.get("role")
    return text, {"type": "message", "role": role if role in ("user", "assistant") else "assistant", "content": text}


def prune_pre_checkpoint_items(
    items: _Rows,
    retained_user_token_budget: int = RETAINED_USER_MESSAGE_TOKEN_BUDGET,
    retained_summary_token_budget: int = RETAINED_SUMMARY_TOKEN_BUDGET,
    enable_summary_retention: bool = True, item_sources: Optional[list[Any]] = None,
) -> _Rows:
    """Restructure Responses input around the newest compaction checkpoint.

    The server drops every input item preceding a replayed ``compaction`` item (live-verified Aug 2026), erasing the
    user's plaintext asks and any local-compression summary (#90975). Rebuild as::

        [checkpoint run] + [retained user & summary messages (newest-first budget)] + [post]

    - The NEWEST contiguous run of checkpoints wins; relative order is preserved.
    - User messages are kept verbatim within ``retained_user_token_budget``; the boundary message keeps its head
      (delegated brief: tail) when it only partially fits (strings or text-only typed ``input_text`` parts, preserving
      part metadata). An oversized unsupported/mixed-content boundary stops older user retention rather than
      substituting an older ask. A recognized image-only user message is retained whole at one-token cost.
    - Summaries are retained whole within ``retained_summary_token_budget``, never sliced (it would corrupt their
      framing) and never duplicated, so repeated checkpoints stay idempotent.
    - ``item_sources`` (parallel to ``items``) is the raw chat message each item came from. Conversion can be lossy
      for summaries (merge-into-tail carrier → typed ``function_call_output``; assistant carrier shadowed by a stale
      replay), so a source that is itself a canonical summary carrier is retained from the SOURCE (#90976). A user
      item's source may also carry request-local recall ownership (``memory_context.recall_spans``).
    - ``enable_summary_retention`` is a test override, not a config surface.
    """
    run = _newest_checkpoint_run(items) if isinstance(items, list) else None
    if run is None:
        return items
    first, end = run
    has_sources = isinstance(item_sources, list) and len(item_sources) == len(items)
    pre, sources = items[:first], item_sources[:first] if has_sources else [None] * first
    brief = _delegated_brief(pre, sources)
    kept = _Retention(max(0, int(retained_user_token_budget)), max(0, int(retained_summary_token_budget)),
                      is_summary=_is_summary_item if enable_summary_retention else lambda _row: False)
    for item, source in zip(reversed(pre), reversed(sources)):
        if isinstance(item, dict):
            kept.offer(item, source, is_brief=item is brief)
    result = items[first:end] + kept.kept[::-1] + items[end:]
    logger.debug("Pruned pre-checkpoint items: %d input -> %d retained (user_rem=%d, summary_rem=%d)",
                 len(items), len(result), kept.users_left, kept.summaries_left)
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

    Drives one-shot recovery (strip, disable for the route, retry), so matching is narrow (#82777): a transient 5xx
    that merely ECHOES the request, or a field name without rejection language, must not downgrade native compaction.
    An unknown status passes, since some transports surface only a message string.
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


def merge_interim_reasoning_items(prior_items: Any, new_items: Any) -> _Rows:
    """Merge ``codex_reasoning_items`` across Codex incomplete-continuation dedup.

    The continuation re-emits neither the EARLIER response's checkpoint nor its Persistent timing items
    (``reasoning_deadline`` …), so a blind overwrite drops the only copy: newer items win, prior checkpoints are
    prepended unless the newer payload has its own, and timing items are kept with their ids.
    """
    from agent import codex_responses_adapter
    from session_rules.checkpoints import has_compaction_checkpoint, is_compaction_item

    # A process from before v1.0.6 holds an adapter without the timing types; the shim still routes its
    # turn_truncation here, so fall back to the same set instead of raising ImportError mid-turn.
    timing_types = vars(codex_responses_adapter).get("_TIMING_ITEM_TYPES", _TIMING_ITEM_TYPES)
    new = list(new_items) if isinstance(new_items, list) else []
    keep_checkpoints = not has_compaction_checkpoint(new)
    new_ids = {item["id"] for item in new if isinstance(item, dict) and item.get("id")}

    def carried(item: Any) -> bool:
        if keep_checkpoints and is_compaction_item(item):
            return True
        return isinstance(item, dict) and item.get("type") in timing_types and (
            item.get("id") not in new_ids and item not in new)

    return [item for item in (prior_items if isinstance(prior_items, list) else []) if carried(item)] + new


# --- Compaction on request via Responses ``compaction_trigger`` ------------------------------------------
# ``/compress`` and automatic compaction on official Codex OAuth both keep the full plaintext transcript locally
# and rebuild the wire around the newest ``type == "compaction"`` checkpoint: send the active history with a terminal
# ``{"type": "compaction_trigger"}`` item, attach the stamped opaque checkpoint to the newest assistant row
# (preserving every plaintext message so model switches, fallbacks, or disabled replay never lose history),
# and run inside ``_run_summary_dispatch``'s attempt lifecycle. Any non-cancel failure falls back to the
# local summarizer.

NATIVE_COMPACTION_CHECKPOINT_NOTICE = (
    "[Context compacted natively by the Responses API — encrypted compaction checkpoint attached.]"
)


def _checkpoint_payloads(messages: _Rows) -> set[str]:
    from session_rules.checkpoints import is_usable_checkpoint

    rows = (msg.get("codex_reasoning_items") for msg in messages if isinstance(msg, dict))
    return {item["encrypted_content"] for items in rows if isinstance(items, list)
            for item in items if is_usable_checkpoint(item)}


def has_new_native_compaction_checkpoint(
    original_messages: _Rows, compressed: _Rows,
) -> bool:
    """True when ``compressed`` carries a ``compaction`` checkpoint not already in ``original_messages``.
    Stateless, so no flag on the compressor can leak across cancelled, superseded, or store-less attempts."""
    return not _checkpoint_payloads(compressed) <= _checkpoint_payloads(original_messages)


@dataclass(frozen=True, slots=True)
class _NativeRoute:
    """The Responses destination a ``compaction_trigger`` request goes to."""

    is_codex_backend: bool
    is_xai_responses: bool
    endpoint: Any
    context_management: _Rows


def _resolve_native_manual_route(agent: Any, *, force: bool, focus_topic: Optional[str]) -> Optional[_NativeRoute]:
    """The route when this compaction should try native ``compaction_trigger``, else ``None``. Automatic ones do so
    on the Codex subscription; elsewhere only ``/compress`` does and the server compacts by its own threshold."""
    if (focus_topic or "").strip() or agent.api_mode != "codex_responses" or not agent._codex_reasoning_replay_enabled:
        return None
    from agent.compaction.context_compressor import ContextCompressor

    if not isinstance(agent.context_compressor, ContextCompressor) or not callable(
            getattr(getattr(agent.client, "responses", None), "create", None)):
        return None
    from agent.codex_responses_adapter import classify_responses_route

    is_codex_backend, is_xai_responses, endpoint = classify_responses_route(agent)
    if not force and not is_codex_backend:
        return None
    context_management = native_compaction_context_management(
        agent, is_codex_backend=is_codex_backend, is_xai_responses=is_xai_responses, endpoint=endpoint,
    )
    if not context_management:
        return None
    return _NativeRoute(is_codex_backend, is_xai_responses, endpoint, context_management)


def _extract_compaction_items(
    final_response: Any, *, issuer_kind: str, issuer_model: Optional[str],
) -> _Rows:
    """Extract and provenance-stamp ``type == "compaction"`` items from a completed Responses object."""
    output = getattr(final_response, "output", None)
    if str(getattr(final_response, "status", "") or "").strip().lower() != "completed" or not (
            isinstance(output, list) and output):
        return []
    from agent.codex_responses_adapter import _normalize_codex_response
    from session_rules.checkpoints import is_usable_checkpoint

    normalized_msg, _ = _normalize_codex_response(
        final_response, issuer_kind=issuer_kind, issuer_model=issuer_model, recover_leaked_tool_call=False,
    )
    items = normalized_msg.codex_reasoning_items
    return [item for item in items if is_usable_checkpoint(item)] if isinstance(items, list) else []


def _build_compacted_messages(
    messages: _Rows, compaction_items: _Rows, carrier: Optional[int] = None,
) -> _Rows:
    """Preserve plaintext history and attach the new checkpoint to the newest assistant row, or to the one at
    index *carrier* when the checkpoint covers the rows before it."""
    from agent.compaction.context_compressor import (
        _fresh_compaction_message_copy,
        _last_assistant_index,
        drop_shadowed_checkpoints,
    )
    from session_rules.checkpoints import is_compaction_item

    compacted = [_fresh_compaction_message_copy(m) if isinstance(m, dict) else m for m in messages]
    at = _last_assistant_index(compacted) if carrier is None else carrier
    if at < 0:
        compacted.append({"role": "assistant", "content": NATIVE_COMPACTION_CHECKPOINT_NOTICE})
    row = compacted[at]
    existing = row.get("codex_reasoning_items")
    row["codex_reasoning_items"] = list(compaction_items) + [
        item for item in (existing if isinstance(existing, list) else []) if not is_compaction_item(item)]
    drop_shadowed_checkpoints(compacted)
    return compacted


def _trigger_request(
    agent: Any, route: _NativeRoute, messages: _Rows, system_message: Optional[str],
) -> dict[str, Any]:
    """A normal turn's request over *messages*, asking for a checkpoint instead of a reply."""
    from agent.memory_context import mark_stored_recall_spans
    from agent.turn_context import effective_system_prompt
    from agent.turn_surface_tools import request_tools

    # The instructions of a normal turn: they key the prompt cache.
    sys_prompt = effective_system_prompt(agent, agent._cached_system_prompt or system_message)
    # Stored rows handed in: the recall each owns is derived from its own provenance, never read off the row.
    api_messages = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + \
        mark_stored_recall_spans(list(messages), fresh=True)
    kwargs = agent._get_transport().build_kwargs(
        model=agent.model,
        messages=agent._prepare_messages_for_non_vision_model(api_messages),
        tools=request_tools(agent, agent.tools),
        reasoning_config={"enabled": True, "effort": "low"},
        session_id=agent.session_id,
        cache_scope_id=agent._prompt_cache_scope or agent.session_id,
        base_url=agent.base_url,
        timeout=agent._resolved_api_call_timeout(),
        provider=agent.provider,
        is_codex_backend=route.is_codex_backend,
        is_xai_responses=route.is_xai_responses,
        replay_encrypted_reasoning=True,
        context_management=route.context_management,
    )
    kwargs.pop("context_management", None)
    kwargs["input"] = [*(kwargs.get("input") or []), {"type": "compaction_trigger"}]
    return kwargs


def try_native_manual_compaction(
    agent: Any, messages: _Rows, *, system_message: Optional[str], force: bool,
    focus_topic: Optional[str], check_stale: Optional[Callable[[Any], None]] = None,
) -> Optional[_Rows]:
    """Attempt compaction via Responses ``compaction_trigger``; returns checkpointed
    messages or ``None`` to fall back to the local summarizer. A cancellation (a ``BaseException``) propagates."""
    if not messages:
        return None
    try:
        route = _resolve_native_manual_route(agent, force=force, focus_topic=focus_topic)
        if route is None:
            return None
        ready = _attach_ready_checkpoint(agent, messages)
        if ready is not None:
            return _native_success(agent, ready, "prepared ahead", check_stale)
        request = _trigger_request(agent, route, messages, system_message)
        items = _checkpoint_request(agent, route, request, len(messages)).send()
        if not items:
            return None
        return _native_success(
            agent, _build_compacted_messages(messages, items), "via compaction_trigger", check_stale)
    except Exception as exc:
        logger.warning(
            "Native compaction via compaction_trigger failed (%s: %s); falling back to local summarizer",
            type(exc).__name__, exc, exc_info=True,
        )
        return None


def _native_success(
    agent: Any, compacted: _Rows, how: str, check_stale: Optional[Callable[[Any], None]],
) -> _Rows:
    """Leave the compressor as a successful compaction does, waiting for the next real token count."""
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
    logger.info("Native compaction succeeded %s: %d messages", how, len(compacted))
    return compacted


@contextlib.contextmanager
def _closed_on_cancel(guard: Any) -> Iterator[None]:
    """Close *guard*'s stream from a watcher thread as soon as the host cancels."""
    from agent.memory_provider import spawn_context_thread

    done = threading.Event()

    def watch() -> None:
        while not done.wait(0.05):
            if guard.cancel_requested():
                guard.close_attempt_stream("cancelled native compaction stream close failed")
                return

    watcher = spawn_context_thread(watch, name="native-manual-compaction-cancel", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        guard.finish()
        watcher.join(timeout=0.5)


@dataclass(frozen=True, slots=True)
class CheckpointRequest:
    """One ``compaction_trigger`` request, self-contained: a background pass holds no agent."""

    client: Any
    kwargs: dict[str, Any]
    issuer_kind: str
    issuer_model: Optional[str]
    timeout: Optional[float]
    covered: int  # how many of the chat's rows, from the first, the request carries

    def send_background(self) -> Optional[_Rows]:
        # Retirement shuts down in-flight sockets on the shared client, even while a stream is reading.
        from dataclasses import replace
        from openai import OpenAI
        from agent.process_bootstrap import build_keepalive_http_client
        from agent.ssl_verify import resolve_httpx_verify

        if not isinstance(self.client, OpenAI):
            return self.send()
        url = str(self.client.base_url)
        transport = build_keepalive_http_client(url, verify=resolve_httpx_verify(base_url=url))
        if transport is None:
            return self.send()
        with self.client.copy(http_client=transport) as client:
            return replace(self, client=client).send()

    def send(self) -> Optional[_Rows]:
        """The stamped checkpoint items, or None when the server returned none. Honours this thread's auxiliary
        cancel source and progress hook; raises ``AuxiliaryExplicitCancellation`` once cancelled."""
        from agent.auxiliary_client import AuxiliaryExplicitCancellation, _CodexStreamGuard
        from agent.usage_pricing import normalize_usage

        # Pass client=None so a timeout closes only this attempt's stream, never the chat's client.
        guard = _CodexStreamGuard(None, self.timeout)
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()
        with _closed_on_cancel(guard):
            try:
                completed, response, usage = self._receive(guard)
            except Exception as exc:
                if guard.cancel_requested():
                    raise AuxiliaryExplicitCancellation() from exc
                raise
        if not completed:
            logger.warning("Native compaction stream ended before response.completed")
            return None
        items = _extract_compaction_items(response, issuer_kind=self.issuer_kind, issuer_model=self.issuer_model)
        if not items:
            logger.warning("Native compaction via compaction_trigger returned no checkpoint item")
            return None
        tokens = normalize_usage(usage, api_mode="codex_responses")
        logger.info("Native compaction checkpoint: in=%d cached=%d out=%d", tokens.prompt_tokens,
                    tokens.cache_read_tokens, tokens.output_tokens)
        return items

    def _receive(self, guard: Any) -> tuple[bool, Any, Any]:
        """``(completed, response, usage)`` of the request, streamed under *guard*."""
        from agent.auxiliary_client import AuxiliaryExplicitCancellation, _close_quietly
        from agent.codex_runtime import _consume_codex_event_stream
        from agent.sdk_transform_bypass import bypass_sdk_request_transform

        completed = False

        def on_event(ev: Any) -> None:
            nonlocal completed
            ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else None)
            completed = completed or ev_type == "response.completed"
            guard.on_event(ev)

        guard.start()
        stream = self.client.responses.create(**bypass_sdk_request_transform({**self.kwargs, "stream": True}))
        guard.adopt_stream(stream)
        if guard.cancel_requested():
            guard.close_attempt_stream("late cancelled native compaction stream close failed")
            raise AuxiliaryExplicitCancellation()
        try:
            if hasattr(stream, "output"):  # the whole response instead of a stream
                completed, response, usage = True, stream, None
            else:
                model = str(self.issuer_model or self.kwargs.get("model") or "")
                response = _consume_codex_event_stream(stream, model=model, on_event=on_event)
                usage = response.usage
        finally:
            guard.release_stream(stream)
            _close_quietly(stream, "native compaction stream close failed")
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()
        return completed, response, usage


def _checkpoint_request(agent: Any, route: _NativeRoute, kwargs: dict[str, Any], covered: int) -> CheckpointRequest:
    from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity

    timeout = agent._resolved_api_call_timeout()
    return CheckpointRequest(
        client=agent.client, kwargs=kwargs, covered=covered,
        issuer_kind=_classify_responses_issuer(
            is_xai_responses=route.is_xai_responses, is_codex_backend=route.is_codex_backend, base_url=agent.base_url,
            endpoint=route.endpoint,
        ),
        issuer_model=_wire_model_identity(kwargs.get("model") or agent.model),
        timeout=float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else None,
    )


def checkpoint_route(agent: Any) -> str:
    """Digest of what a checkpoint is asked with beside the messages: route, model, instructions and tools."""
    from agent.turn_context import effective_system_prompt
    from agent.turn_surface_tools import request_tools

    facts = [agent.provider, agent.base_url, agent.model, effective_system_prompt(agent, agent._cached_system_prompt),
             request_tools(agent, agent.tools)]
    return hashlib.blake2b(json.dumps(facts, default=str).encode(), digest_size=16).hexdigest()


def _open_tool_call(messages: _Rows) -> bool:
    """The last assistant row that calls tools still waits for one of its results."""
    answered: set[Any] = set()
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            answered.add(msg.get("tool_call_id"))
        elif msg.get("role") == "assistant" and msg.get("tool_calls"):
            return not {call.get("id") for call in msg["tool_calls"]} <= answered
    return False


def checkpoint_ahead(
    agent: Any, messages: _Rows, sent: Optional[tuple[dict[str, Any], int]],
) -> Optional[CheckpointRequest]:
    """The chat's last request, as sent, asking for a checkpoint instead of a reply; None when *sent* is not the
    request the newest assistant row answered or this route takes none. That row and its open tool calls stay
    outside. A Persistent request (no reasoning limit) is left to the inline path, which asks at low effort."""
    from agent.compaction.context_compressor import _last_assistant_index

    route = _resolve_native_manual_route(agent, force=False, focus_topic=None)
    if route is None or sent is None:
        return None
    kwargs, covered = sent
    items, effort = kwargs.get("input"), (kwargs.get("reasoning") or {}).get("effort")
    if (not isinstance(items, list) or "input" in (kwargs.get("extra_body") or {}) or effort == "disabled"
            or not 0 < covered == _last_assistant_index(messages) or _open_tool_call(messages[:covered])):
        return None
    from agent.codex_runtime import _sanitize_consumer_codex_request

    request = _sanitize_consumer_codex_request(agent, kwargs)
    request.pop("context_management", None)
    request["input"] = [*items, {"type": "compaction_trigger"}]
    return _checkpoint_request(agent, route, request, covered)


def _attach_ready_checkpoint(agent: Any, messages: _Rows) -> Optional[_Rows]:
    """*messages* with the checkpoint prepared ahead (or the one still being written, once it lands) on the row
    it was asked for, or None: nothing fits, the server compacted later rows meanwhile, or the rows since it
    would by themselves fill the prompt to the trigger again."""
    from agent.compaction.modes.prepared import PreparedCompaction
    from agent.model_metadata import estimate_request_tokens_rough
    from agent.turn_surface_tools import request_tools
    from session_rules.checkpoints import newest_checkpoint_carrier

    compressor = agent.context_compressor
    state = compressor.prepared_compaction
    if not isinstance(state, PreparedCompaction):
        return None
    state.restore(compressor)
    ready = state.take_checkpoint(messages, compressor._session_id, checkpoint_route(agent), compressor.last_prompt_tokens)
    if ready is None:
        return None
    carrier = ready.compress_end - 1
    if newest_checkpoint_carrier(messages, "codex_reasoning_items") > carrier or estimate_request_tokens_rough(
            messages[carrier:], system_prompt=agent._cached_system_prompt or "",
            tools=request_tools(agent, agent.tools) or None) >= compressor.threshold_tokens:
        state.discard("too little covered", "superseded")
        logger.info("prepared compaction: checkpoint not attached session=%s (too little covered)", agent.session_id)
        return None
    from agent.compaction.host_views import compaction_attempt_id

    state.checkpoint_attached(ready, compaction_attempt_id(agent))
    return _build_compacted_messages(messages, list(ready.items), carrier)


def wrap_compress_with_native_manual(
    agent: Any, compress_fn: Callable[..., Any], *, system_message: Optional[str], force: bool,
    focus_topic: Optional[str], check_stale: Optional[Callable[[Any], None]] = None,
) -> Callable[..., Any]:
    """Wrap ``compress_fn`` so native ``compaction_trigger`` runs first inside ``_run_summary_dispatch``."""
    if (focus_topic or "").strip():
        return compress_fn

    def _dispatch(msgs: _Rows, **kw: Any) -> Any:
        compacted = try_native_manual_compaction(
            agent, msgs, system_message=system_message, force=force, focus_topic=focus_topic, check_stale=check_stale,
        )
        return compacted if compacted is not None else compress_fn(msgs, **kw)

    return _dispatch


# --- Codex app-server compaction ---------------------------------------------------------------------------
# The route ``compress_context`` takes for Codex-owned threads. ``agent.compaction.conversation_compression`` imports it at
# module level, so nothing here imports the facade at module level (import cycle): its shared helpers are
# imported inside the functions that use them.


def _codex_compaction_cooldown_remaining(agent: Any) -> float:
    """Seconds left on this session's compaction-failure cooldown (0 = clear)."""
    from agent.compaction.protocols import CooldownEngine

    compressor = agent.context_compressor
    if not isinstance(compressor, CooldownEngine):
        return 0.0
    try:
        state = compressor.get_active_compression_failure_cooldown(refresh=True)
    except Exception:
        _codex_logger.debug("codex compaction cooldown lookup failed", exc_info=True)
        return 0.0
    try:
        return max(0.0, float(state.get("remaining_seconds") or 0.0)) if state else 0.0
    except (TypeError, ValueError):
        return 0.0


def _record_codex_compaction_failure(agent: Any, error: str) -> None:
    """Arm the shared compression-failure cooldown after a failed codex compaction: the transcript is returned
    unchanged, so without it the still-over-threshold session would retry every turn."""
    from agent.compaction.context_compressor import _SUMMARY_FAILURE_COOLDOWN_SECONDS
    from agent.compaction.conversation_compression import _swallow
    from agent.compaction.protocols import CooldownEngine
    compressor = agent.context_compressor
    if not isinstance(compressor, CooldownEngine):
        return
    with _swallow('codex compaction cooldown persist failed', exc_info=True):
        compressor._record_compression_failure_cooldown(_SUMMARY_FAILURE_COOLDOWN_SECONDS, error)


@dataclass(frozen=True, slots=True)
class _CodexSkip:
    """Why Codex is not asked to compact, and how the attempt is recorded."""

    reason: str
    status: str
    failure_class: str


def _codex_compaction_skip(agent: Any, session: Any, *, force: bool) -> Optional[_CodexSkip]:
    from agent.compaction.route_plan import codex_app_server_mode

    if not force:
        mode = codex_app_server_mode(agent.codex_app_server_auto_compaction)
        if mode != "hermes":
            return _CodexSkip(f"mode={mode} force=false", "skipped", f"codex_auto_{mode}")
        # Automatic entrypoints honor the compressor-owned cooldown: a recent compaction
        # failed, and retrying every turn is what thrashes.
        remaining = _codex_compaction_cooldown_remaining(agent)
        if remaining > 0:
            return _CodexSkip(f"failure cooldown active for {remaining:.0f}s", "blocked", "blocked:cooldown")
    if session is None:
        return _CodexSkip("no active codex thread", "skipped", "codex_no_thread")
    return None


def _book_codex_compaction(agent: Any, result: Any, messages: list, approx_tokens: Optional[int]) -> None:
    from agent.codex_runtime import _record_codex_app_server_compaction, _record_codex_app_server_usage
    from agent.context_engine import ContextEngine  # the pre-package flat module defines it too

    _record_codex_app_server_compaction(agent, result, approx_tokens=approx_tokens, force=True)
    # A compact-only turn sampled no request on the compacted thread: its reading is the old history's
    # price or codex's post-install estimate (inputTokens=0). Account it, but leave the verdict to the
    # next real turn; only a ContextEngine declares update_from_response.
    if isinstance(agent.context_compressor, ContextEngine):
        _record_codex_app_server_usage(agent, result, messages=messages, adjudicate=False)


def _codex_compaction_failed(result: TurnResult) -> bool:
    return bool(result.interrupted or result.error)


def _compact_owned_codex_thread(agent: Any, session: Any, heartbeat: Any) -> Optional[TurnResult]:
    """Compact *session* while still owned by *agent*, or return None on detach/swap."""
    from agent.codex_runtime import _close_codex_session
    try:
        result = session.compact_thread() if agent._codex_session is session else None
    except BaseException:
        heartbeat.stop("context compression failed")
        raise
    if result is None or agent._codex_session is not session:
        heartbeat.stop("context compression cancelled")
        return None
    heartbeat.stop("context compression failed" if _codex_compaction_failed(result) else "context compression completed")
    # stop() joins the heartbeat and persists activity; teardown can replace the session during either.
    if agent._codex_session is not session:
        return None
    if result.should_retire:
        _close_codex_session(agent)
    return result


def _compress_context_via_codex_app_server(
    agent: Any, messages: list, system_message: Optional[str], *, approx_tokens: Optional[int] = None,
    task_id: str = "default", force: bool = False, started_at: float, attempt_seed: dict[str, Any],
) -> tuple[list, str]:
    """Route compaction to Codex app-server for Codex-owned threads.
    Rewriting the local transcript would not shrink the Codex thread, so Codex compacts its own thread and
    Hermes' transcript is left unchanged. Every exit, raising ones included, logs one attempt record."""
    from agent.compaction.ui.telemetry import _emit_bypassed_attempt_telemetry
    from agent.compaction.conversation_compression import (
        COMPACTION_STATUS, _emit_compaction_done, _existing_system_prompt, _swallow,
    )
    from agent.compaction.persistence.locks import _CompressionActivityHeartbeat
    from agent.tool_guardrails import _reset_read_dedup_caches
    from agent.session_activity import compaction_persists_session_activity

    def _record(commit_status: str, failure_class: Optional[str], method: str = "none") -> None:
        _emit_bypassed_attempt_telemetry(
            agent, started_at, commit_status=commit_status, failure_class=failure_class, approx_tokens=approx_tokens,
            route="codex_app_server", method=method, attempt_seed=attempt_seed,
        )

    sid, tokens = agent.session_id or "none", f"{approx_tokens:,}" if approx_tokens else "unknown"
    session = agent._codex_session  # read once: only this session may take the request or own its result
    skip = _codex_compaction_skip(agent, session, force=force)
    if skip is not None:
        _codex_logger.info("codex app-server compaction skipped: %s (session=%s messages=%d tokens=~%s)", skip.reason,
                           sid, len(messages), tokens)
        _record(skip.status, skip.failure_class)
        return messages, _existing_system_prompt(agent, system_message)
    _codex_logger.info("codex app-server compaction started: session=%s messages=%d tokens=~%s", sid, len(messages),
                       tokens)
    with contextlib.suppress(Exception):
        agent._emit_status(COMPACTION_STATUS)
    heartbeat = _CompressionActivityHeartbeat(
        agent, emit_client_status=True,
        persist_activity=compaction_persists_session_activity(agent, attempt_seed.get("trigger_source")),
    ).start()
    try:
        result = _compact_owned_codex_thread(agent, session, heartbeat)
    except BaseException as exc:
        # Same class shape as the Hermes route's raising exits; the caller still gets the original error.
        _record("aborted", f"exception:{type(exc).__name__}")
        raise
    if result is None:
        _codex_logger.info("codex app-server compaction dropped: the codex session was closed or replaced (session=%s)",
                           sid)
        _record("aborted", "codex_session_changed")
        return messages, _existing_system_prompt(agent, system_message)
    failed = _codex_compaction_failed(result)
    if failed:
        with contextlib.suppress(Exception):
            agent._emit_warning(f"⚠ Codex app-server compaction failed: {result.error}")
        _record_codex_compaction_failure(agent, str(result.error or "compaction interrupted"))
        _record("failed", "codex_compaction_failed")
        return messages, _existing_system_prompt(agent, system_message)
    with _swallow('codex compaction bookkeeping failed', exc_info=True):
        _book_codex_compaction(agent, result, messages, approx_tokens)
    _reset_read_dedup_caches(task_id, session_id=agent.session_id or "", agent=agent)
    _codex_logger.info("codex app-server compaction done: session=%s thread=%s turn=%s", sid, result.thread_id or "",
                       result.turn_id or "")
    existing_prompt = _existing_system_prompt(agent, system_message)
    _record("committed", None, method="provider")
    # Terminal edge only on success, matching the main compress_context() gating.
    _emit_compaction_done(agent)
    return messages, existing_prompt
