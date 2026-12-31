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
import re
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, runtime_checkable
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
    if is_xai_responses or (endpoint is not None and not endpoint.native_compaction) or not is_native_compaction_model(
        agent.model, provider=agent.provider, base_url=agent.base_url,
    ):
        return None
    trusted_proxy = bool(agent.capabilities.get("openai_native_compaction", False))
    if not trusted_proxy and not is_direct_openai_route(agent.base_url, is_codex_backend=is_codex_backend):
        return None

    configured = agent.codex_responses_compact_threshold
    if is_codex_backend and _explicit_threshold(agent) is None and (
            0 < plan.threshold_tokens < plan.context_window):
        # Hermes asks for the checkpoint itself at its own trigger (``try_native_manual_compaction``). The server's own
        # trigger stays above it as a net: a checkpoint it writes unasked holds every user message word for word,
        # and the replay adds them again, so each one is larger than the last until every reply compacts.
        threshold = (plan.threshold_tokens + plan.context_window) // 2
    else:
        threshold = resolve_compact_threshold(configured, plan.threshold_tokens)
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


def _as_control(text: str, spans: list[tuple[int, int, int]]) -> str:
    """``text`` with each injection ``[plugin + "\\n\\n"][block]`` written as full injection writes it: ``[block]["\\n\\n" + plugin]``."""
    out, pos = [], 0
    for start, stop, owned in spans:
        segment = text[start:stop]
        out += [text[pos:start], segment[-owned:], segment[-owned - 2:-owned], segment[:-owned - 2]]
        pos = stop
    return "".join(out) + text[pos:]


def _restore_order(control: str, kept: str, spans: list[tuple[int, int, int]]) -> Optional[str]:
    """The head ``kept`` of ``control`` emitted in the request's order: the same characters, so the same cost.

    An injection kept whole goes back to ``[plugin + "\\n\\n"][block]``. One the cut reaches after its whole block, with ``k``
    characters of ``"\\n\\n" + plugin``, becomes ``[plugin[:k - 2] + "\\n\\n"][block]`` (``k < 2``: the ``k`` separator characters
    before the block): the control's plugin prefix, recall last. One cut inside its block keeps the control's own head
    (the pre-existing outcome). ``None`` when ``kept`` is not a head of ``control``."""
    if not control.startswith(kept):
        return None
    cut, out, pos = len(kept), [], 0
    for start, stop, owned in spans:
        if cut <= start:
            break
        block = control[start:start + owned]
        sep, plugin = control[start + owned:start + owned + 2], control[start + owned + 2:stop]
        out.append(kept[pos:start])
        if cut >= stop:
            out.append(plugin + sep + block)
            pos = stop
            continue
        if cut >= start + owned:
            k = cut - start - owned
            out.append((plugin[:k - 2] + sep if k >= 2 else sep[:k]) + block)
        else:
            out.append(kept[start:cut])
        pos = cut
        break
    return "".join(out) + kept[pos:cut]


def _cut_keeping_recall(content: Any, budget: int, spans: Optional[list[list[tuple[int, int, int]]]]) -> Any:
    """``content`` (a string, or text-only ``input_text`` parts) cut to ``budget`` like the full-injection control, emitted in
    the request's order.

    The request writes each user row ``[lead][plugin + "\\n\\n"][block]`` (recall last: the newest fence it carries); full
    injection writes ``[lead][block]["\\n\\n" + plugin]``. The item's genuine injections (``spans``, from
    ``memory_context.resolve_recall_spans``) are rewritten as the control (``_as_control``), the control is cut with the
    existing budget functions and its head is emitted back in the request's order (``_restore_order``). ``None`` without spans (the caller
    cuts as before)."""
    texts = [content] if isinstance(content, str) else [part["text"] for part in content]
    if not spans or len(spans) != len(texts) or not any(spans):
        return None
    controls = [_as_control(text, found) for text, found in zip(texts, spans)]
    if isinstance(content, str):
        return _restore_order(controls[0], _text_within_budget(controls[0], budget, tail=False), spans[0])
    parts = _truncate_input_text_parts([{**part, "text": text} for part, text in zip(content, controls)], budget, tail=False)
    out = []
    for at, part in enumerate(parts):
        text = _restore_order(controls[at], part["text"], spans[at])
        if text is None:
            return None
        out.append({**part, "text": text})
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


def _standalone_handoff(text: str) -> Optional[str]:
    """Unwrap prior context only when every merge has a matching frame.

    Taking the last delimiter alone could promote a quoted handoff in the
    user's words. Nested merges have one leading header per delimiter.
    """
    from session_rules import turns

    head = text.lstrip()
    depth = 0
    while head.startswith(turns._MERGED_PRIOR_CONTEXT_HEADER):
        head = head[len(turns._MERGED_PRIOR_CONTEXT_HEADER):].lstrip()
        depth += 1
    parts = head.split(turns._MERGED_SUMMARY_DELIMITER)
    if len(parts) != depth + 1:
        return None
    for part in parts[1:] if depth else parts:
        body, end, tail = part.partition(turns._SUMMARY_END_MARKER)
        if (turns.classify_summary_content(body) != "standalone" or not end or end in tail
                or not body.endswith("\n") or (tail and not tail.startswith("\n"))):
            return None
    return parts[-1].lstrip()


def _bound_handoff_archive(handoff: str) -> str:
    """Bound only an intact historical archive list in its generated position."""
    from agent.compaction.attempt import SKILL_SAFETY_RULE
    from agent.compaction.skills import _LEAN_RECOVERY_HEADING, _build_recovery_footer
    from session_rules.turns import _SUMMARY_END_MARKER
    from tools.results import ARCHIVE_LIST_HEADING, bounded_archive_list

    body, end, _ = handoff.partition("\n\n" + _SUMMARY_END_MARKER)
    body = body.removesuffix("\n\n" + SKILL_SAFETY_RULE)
    before, heading, listing = body.partition("\n\n" + ARCHIVE_LIST_HEADING + "\n")
    if not end or not heading or "\n" + ARCHIVE_LIST_HEADING + "\n" in before:
        return handoff
    # Validate against the generator, not a mention of session_search in a quote.
    recovery = "\n" + _LEAN_RECOVERY_HEADING + "\n"
    if before.count(recovery) != 1:
        return handoff
    _, sep, footer = before.partition("\n" + recovery)
    fields = re.fullmatch(r"The ([0-9]{1,12}) .*session_id='([^'\r\n]+)'.*", footer)
    if not fields:
        return handoff
    current = _build_recovery_footer(fields[2], int(fields[1]))
    # Pre-role-filter handoffs used different wording too. Accept only the
    # complete historical form; replay the original footer unchanged.
    historical = current.replace("earlier visible messages", "earlier reasoning", 1).replace(
        ", role_filter='user,assistant,tool', detail='full'", ""
    )
    if sep + footer not in (current, historical):
        return handoff
    # Every generated entry names one distinct file in the same archive
    # directory. Never consume an annotation or a second path as part of it.
    rows = listing.split("\n")
    root = rows[0].partition("/cache/pruned/")[0]
    if len(set(rows)) != len(rows) or {".", ".."}.intersection(root.split("/")):
        return handoff
    if not re.fullmatch(r"- (?:~|[A-Za-z]:)?(?:/[\w.-]+)*", root):
        return handoff
    path = re.compile(re.escape(root) + r"/cache/pruned/[A-Za-z0-9_.-]+\.(?:json|txt)")
    if not all(path.fullmatch(row) for row in rows):
        return handoff
    bounded = bounded_archive_list([row[2:] for row in rows])
    return before + bounded + handoff[len(body):] if bounded else handoff


def _fit_handoff(text: str, budget: int) -> Optional[str]:
    """Elide prose first. Only a verified archive list may shrink in the
    protected suffix; never slice the end marker or a live request.
    """
    from agent.compaction.attempt import SKILL_SAFETY_HEADING
    from agent.compaction.skills import (
        _LEAN_RECOVERY_HEADING, _LEAN_USER_MESSAGES_HEADING, _PRUNED_SKILLS_SECTION_HEADING,
    )
    from agent.compaction.stubs import ELISION_MARKER_MAX_LEN, SKILL_PRUNED_MARKER_PREFIX, elide
    from session_rules import turns
    from tools.results import ARCHIVE_LIST_HEADING

    handoff = _standalone_handoff(text)
    if handoff is None or _approx_tokens(handoff) <= budget:
        return handoff
    prefixes = (turns.SUMMARY_PREFIX, turns.LEGACY_SUMMARY_PREFIX, *turns._HISTORICAL_SUMMARY_PREFIXES)
    prefix = next(p for p in prefixes if handoff.startswith(p))
    # A snapshot can mention a heading inline. Only skill placeholders
    # need protection wherever they appear, not just on their own line.
    headings = (_LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING, ARCHIVE_LIST_HEADING,
                _PRUNED_SKILLS_SECTION_HEADING, SKILL_SAFETY_HEADING)
    markers = (turns._SUMMARY_END_MARKER, SKILL_PRUNED_MARKER_PREFIX)
    stop = min(handoff.index(m) for m in markers if m in handoff)
    for heading in headings:
        if (at := handoff.find("\n" + heading + "\n")) >= 0:
            stop = min(stop, at + 1)
    # Keep the grounded user snapshot and sections that quote prohibitions
    # and corrections. Never parse a heading inside the verbatim appendix.
    sections = re.split(r"(?m)^(?=## )", handoff[len(prefix):stop].lstrip("\n"))
    protected = (turns.HISTORICAL_TASK_HEADING, "## Constraints & Preferences", "## Errors & Fixes")

    def render(limit: int) -> str:
        # Never replace a short section with a longer omission marker.
        body = "".join(
            section if len(section) <= max(limit, ELISION_MARKER_MAX_LEN + 2) or section.startswith(protected)
            else elide(section, limit) + "\n\n"
            for section in sections
        )
        return prefix + "\n" + body + handoff[stop:]

    # Price the complete rendering, including omission markers, using the
    # same multilingual estimator as the enclosing retention budget.
    low, high = 0, max(map(len, sections))
    best = render(low)
    if _approx_tokens(best) > budget:
        # Even the minimum prose left too little room for the full appendix.
        # The archive follows recovery, so the cut and prose stay unchanged.
        bounded = _bound_handoff_archive(handoff)
        if bounded == handoff:
            return None
        if _approx_tokens(bounded) <= budget:
            return bounded
        handoff = bounded
        best = render(low)
        if _approx_tokens(best) > budget:
            return None
    while low + 1 < high:
        mid = (low + high) // 2
        candidate = render(mid)
        if _approx_tokens(candidate) <= budget:
            low, best = mid, candidate
        else:
            high = mid
    return best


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
    - Summaries are retained whole when possible. An oversized handoff sheds prior
      context, then elides prose. Drop it rather than cut protected text or guess a boundary.
    - ``item_sources`` (parallel to ``items``) is the raw chat message each item came from.
      Conversion can be lossy for summaries (merge-into-tail carrier → typed
      ``function_call_output``; assistant carrier shadowed by a stale replay), so a source
      that is itself a canonical summary carrier is read from the SOURCE and retained as a
      synthesized ``role="assistant"`` message.
    - ``enable_summary_retention`` is a test override, not a config surface.
    - A user item's source row may carry request-local recall ownership (``memory_context.recall_spans``): when that
      item is the cut one, its genuine injections are cut like the full-injection control, recall last.

    The server drops every input item that precedes a replayed ``compaction`` item (live-verified Aug 2026),
    so sending pre-checkpoint history is dead weight AND silently erases the user's plaintext asks —
    including any local-compression summary the agent already produced, which previously vanished here
    because it carries ``role="assistant"``, not ``"user"`` (#90975).
    A summary already retained once (identical text) is never duplicated.
    Without ``item_sources`` (default), retention only sees what survived conversion, matching pre-#90976
    behavior (#90976).
    """
    if not isinstance(items, list) or not items:
        return items
    from session_rules.checkpoints import is_usable_checkpoint
    from session_rules.turns import flatten_message_text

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
        nonlocal summary_remaining
        if not text or text in seen_summary_texts:
            return
        seen_summary_texts.add(text)
        cost = _approx_tokens(text)
        if cost > summary_remaining:
            text = _fit_handoff(text, summary_remaining) if retained_item.get("content") else None
            if text is None:
                logger.warning("Dropped checkpoint handoff: no safe rendering within %d tokens", summary_remaining)
                return
            if text in seen_summary_texts:
                return
            seen_summary_texts.add(text)
            cost = _approx_tokens(text)
            if isinstance(retained_item["content"], list):
                kind = "input_text" if retained_item.get("role") == "user" else "output_text"
                retained_item = {**retained_item, "content": [{"type": kind, "text": text}]}
            else:
                retained_item = {**retained_item, "content": text}
        retained_reversed.append(retained_item)
        summary_remaining -= cost

    from agent.memory_context import owned_recall_spans, resolve_recall_spans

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
            _retain_summary(flatten_message_text(item.get("content")) or text, item)
        elif user_remaining > 0:
            content = item.get("content")
            parts_cost = _input_text_parts_cost(content)
            cost = parts_cost if parts_cost is not None else _approx_tokens(text)
            if cost <= user_remaining:
                retained_reversed.append(item)
                user_remaining -= cost
            else:
                # The recall this row genuinely injected is cut like the full-injection control, kept last.
                spans = resolve_recall_spans(content, owned_recall_spans(source)) if isinstance(source, dict) and \
                    item is not brief and (isinstance(content, str) or parts_cost is not None) else None
                reserved = _cut_keeping_recall(content, user_remaining, spans) if spans else None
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
    """Return ``(is_codex_backend, is_xai_responses, endpoint, context_management)`` when this compaction
    should try native ``compaction_trigger``, else ``None``. Automatic ones do so on the Codex subscription;
    elsewhere only ``/compress`` does and the server compacts by its own threshold."""
    if (focus_topic or "").strip():
        return None
    if agent.api_mode != "codex_responses":
        return None
    if not bool(agent._codex_reasoning_replay_enabled):
        return None
    from agent.compaction.context_compressor import ContextCompressor

    if not isinstance(agent.context_compressor, ContextCompressor):
        return None
    client = agent.client
    responses_api = getattr(client, "responses", None)
    if not callable(getattr(responses_api, "create", None)):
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
    raw_items = normalized_msg.codex_reasoning_items
    if not isinstance(raw_items, list):
        return []
    return [item for item in raw_items if is_usable_checkpoint(item)]


def _build_compacted_messages(
    messages: list[dict[str, Any]], compaction_items: list[dict[str, Any]], carrier: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Preserve plaintext history and attach the new checkpoint to the newest assistant row, or to the one at
    index *carrier* when the checkpoint covers the rows before it."""
    from agent.compaction.context_compressor import (
        _fresh_compaction_message_copy,
        _last_assistant_index,
        drop_shadowed_checkpoints,
    )
    from session_rules.checkpoints import is_compaction_item as _is_compaction_item

    compacted = [_fresh_compaction_message_copy(m) if isinstance(m, dict) else m for m in messages]
    carrier_idx = _last_assistant_index(compacted) if carrier is None else carrier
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
    """Attempt compaction via Responses ``compaction_trigger``; returns checkpointed
    messages or ``None`` to fall back to the local summarizer."""
    if not messages:
        return None

    # Keep heavy runtime imports lazy so importing conversation_compression never pulls
    # Codex/memory/transport modules into minimal bootstrap/updater environments.
    from agent.auxiliary_client import AuxiliaryExplicitCancellation

    try:
        route = _resolve_native_manual_route(agent, force=force, focus_topic=focus_topic)
        if route is None:
            return None
        ready = _attach_ready_checkpoint(agent, messages)
        if ready is not None:
            return _native_success(agent, ready, "prepared ahead", check_stale)

        is_codex_backend, is_xai_responses, _endpoint, context_management = route
        from agent.memory_context import mark_stored_recall_spans
        from agent.turn_context import effective_system_prompt
        from agent.turn_surface_tools import request_tools

        # The instructions of a normal turn: they key the prompt cache.
        sys_prompt = effective_system_prompt(agent, agent._cached_system_prompt or system_message)
        # Stored rows handed in: the recall each owns is derived from its own provenance, never read off the row.
        api_messages = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + \
            mark_stored_recall_spans(list(messages), fresh=True)
        api_messages = agent._prepare_messages_for_non_vision_model(api_messages)
        transport = agent._get_transport()
        timeout = agent._resolved_api_call_timeout()
        cache_scope_id = agent._prompt_cache_scope or agent.session_id

        resp_kwargs = transport.build_kwargs(
            model=agent.model,
            messages=api_messages,
            tools=request_tools(agent, agent.tools),
            reasoning_config={"enabled": True, "effort": "low"},
            session_id=agent.session_id,
            cache_scope_id=cache_scope_id,
            base_url=agent.base_url,
            timeout=timeout,
            provider=agent.provider,
            is_codex_backend=is_codex_backend,
            is_xai_responses=is_xai_responses,
            replay_encrypted_reasoning=True,
            context_management=context_management,
        )
        resp_kwargs.pop("context_management", None)
        input_items = list(resp_kwargs.get("input") or [])
        input_items.append({"type": "compaction_trigger"})
        resp_kwargs["input"] = input_items

        compaction_items = _checkpoint_request(agent, route, resp_kwargs, len(messages)).send()
        if not compaction_items:
            return None
        return _native_success(
            agent, _build_compacted_messages(messages, compaction_items), "via compaction_trigger", check_stale)
    except AuxiliaryExplicitCancellation:
        raise
    except Exception as exc:
        logger.warning(
            "Native compaction via compaction_trigger failed (%s: %s); falling back to local summarizer",
            type(exc).__name__, exc, exc_info=True,
        )
        return None


def _native_success(
    agent: Any, compacted: list[dict[str, Any]], how: str, check_stale: Optional[Callable[[Any], None]],
) -> list[dict[str, Any]]:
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


@dataclass(frozen=True)
class CheckpointRequest:
    """One ``compaction_trigger`` request, self-contained: a background pass holds no agent."""

    client: Any
    kwargs: dict[str, Any]
    issuer_kind: str
    issuer_model: Optional[str]
    timeout: Optional[float]
    covered: int  # how many of the chat's rows, from the first, the request carries

    def send(self) -> Optional[list[dict[str, Any]]]:
        """The stamped checkpoint items, or None when the server returned none. Honours this thread's auxiliary
        cancel source and progress hook; raises ``AuxiliaryExplicitCancellation`` once cancelled."""
        from agent.auxiliary_client import AuxiliaryExplicitCancellation, _close_quietly, _CodexStreamGuard
        from agent.codex_runtime import _consume_codex_event_stream
        from agent.memory_provider import spawn_context_thread
        from agent.sdk_transform_bypass import bypass_sdk_request_transform

        # Pass client=None so a timeout closes only this attempt's stream, never the chat's client.
        guard = _CodexStreamGuard(None, self.timeout)
        if guard.cancel_requested():
            raise AuxiliaryExplicitCancellation()
        done = threading.Event()

        def _watch_cancel() -> None:
            while not done.wait(0.05):
                if guard.cancel_requested():
                    guard.close_attempt_stream("cancelled native compaction stream close failed")
                    return

        watcher = spawn_context_thread(_watch_cancel, name="native-manual-compaction-cancel", daemon=True)
        watcher.start()
        saw_completed = False

        def _on_event(ev: Any) -> None:
            nonlocal saw_completed
            ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else None)
            saw_completed = saw_completed or ev_type == "response.completed"
            guard.on_event(ev)

        try:
            guard.start()
            event_stream = self.client.responses.create(**bypass_sdk_request_transform({**self.kwargs, "stream": True}))
            guard.adopt_stream(event_stream)
            if guard.cancel_requested():
                guard.close_attempt_stream("late cancelled native compaction stream close failed")
                raise AuxiliaryExplicitCancellation()
            try:
                if hasattr(event_stream, "output"):
                    final_response, usage, saw_completed = event_stream, None, True
                else:
                    final_response = _consume_codex_event_stream(
                        event_stream, model=str(self.issuer_model or self.kwargs.get("model") or ""), on_event=_on_event,
                    )
                    usage = final_response.usage
            finally:
                guard.release_stream(event_stream)
                _close_quietly(event_stream, "native compaction stream close failed")
            if guard.cancel_requested():
                raise AuxiliaryExplicitCancellation()
        except Exception as exc:
            if guard.cancel_requested():
                raise AuxiliaryExplicitCancellation() from exc
            raise
        finally:
            done.set()
            guard.finish()
            watcher.join(timeout=0.5)
        if not saw_completed:
            logger.warning("Native compaction stream ended before response.completed")
            return None
        items = _extract_compaction_items(final_response, issuer_kind=self.issuer_kind, issuer_model=self.issuer_model)
        if not items:
            logger.warning("Native compaction via compaction_trigger returned no checkpoint item")
            return None
        from agent.usage_pricing import normalize_usage

        tokens = normalize_usage(usage, api_mode="codex_responses")
        logger.info("Native compaction checkpoint: in=%d cached=%d out=%d", tokens.prompt_tokens,
                    tokens.cache_read_tokens, tokens.output_tokens)
        return items


def _checkpoint_request(agent: Any, route: tuple[bool, bool, Any, list], kwargs: dict[str, Any], covered: int) -> CheckpointRequest:
    from agent.codex_responses_adapter import _classify_responses_issuer, _wire_model_identity

    is_codex_backend, is_xai_responses, endpoint, _ = route
    timeout = agent._resolved_api_call_timeout()
    return CheckpointRequest(
        client=agent.client, kwargs=kwargs, covered=covered,
        issuer_kind=_classify_responses_issuer(
            is_xai_responses=is_xai_responses, is_codex_backend=is_codex_backend, base_url=agent.base_url,
            endpoint=endpoint,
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


def _open_tool_call(messages: list[dict[str, Any]]) -> bool:
    """The last assistant row that calls tools still waits for one of its results."""
    answered: set[Any] = set()
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            answered.add(msg.get("tool_call_id"))
        elif msg.get("role") == "assistant" and msg.get("tool_calls"):
            return not {call.get("id") for call in msg["tool_calls"]} <= answered
    return False


def checkpoint_ahead(
    agent: Any, messages: list[dict[str, Any]], sent: Optional[tuple[dict[str, Any], int]],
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


def _attach_ready_checkpoint(agent: Any, messages: list[dict[str, Any]]) -> Optional[list[dict[str, Any]]]:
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
    state.restore(compressor)  # one the session's previous agent saved when it closed
    ready = state.take_checkpoint(messages, compressor._session_id, checkpoint_route(agent))
    if ready is None:
        return None
    carrier = ready.compress_end - 1
    if newest_checkpoint_carrier(messages, "codex_reasoning_items") > carrier or estimate_request_tokens_rough(
            messages[carrier:], system_prompt=agent._cached_system_prompt or "",
            tools=request_tools(agent, agent.tools) or None) >= compressor.threshold_tokens:
        logger.info("prepared compaction: checkpoint not attached session=%s (too little covered)", agent.session_id)
        return None
    from agent.compaction.host_views import compaction_attempt_id

    state.checkpoint_attached(ready, compaction_attempt_id(agent))
    return _build_compacted_messages(messages, list(ready.items), carrier)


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
    if (focus_topic or "").strip():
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
    """Arm the shared compression-failure cooldown after a failed codex compaction.
    The codex path returns the transcript unchanged, so without a cooldown the still-over-threshold session
    would retry every turn."""
    from agent.compaction.context_compressor import _SUMMARY_FAILURE_COOLDOWN_SECONDS
    from agent.compaction.conversation_compression import _swallow
    from agent.compaction.protocols import CooldownEngine
    compressor = agent.context_compressor
    if not isinstance(compressor, CooldownEngine):
        return
    with _swallow('codex compaction cooldown persist failed', exc_info=True):
        compressor._record_compression_failure_cooldown(_SUMMARY_FAILURE_COOLDOWN_SECONDS, error)


def _compress_context_via_codex_app_server(
    agent: Any, messages: list, system_message: Optional[str], *, approx_tokens: Optional[int] = None,
    task_id: str = "default", force: bool = False, started_at: float, attempt_seed: dict[str, Any],
) -> tuple[list, str]:
    """Route compaction to Codex app-server for Codex-owned threads.
    Rewriting the local transcript would not shrink the Codex thread, so Codex compacts its own thread and
    Hermes' transcript is left unchanged. Every exit, raising ones included, logs one attempt record."""
    from agent.compaction.ui.telemetry import _emit_bypassed_attempt_telemetry
    from agent.context_engine import ContextEngine  # the pre-package flat module defines it too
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

    _sid = agent.session_id or "none"
    _tokens = f"{approx_tokens:,}" if approx_tokens else "unknown"
    from agent.compaction.route_plan import codex_app_server_mode

    auto_mode = codex_app_server_mode(agent.codex_app_server_auto_compaction)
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
    codex_session = agent._codex_session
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
    failed = bool(result.interrupted or result.error)
    _activity_heartbeat.stop("context compression failed" if failed else "context compression completed")
    if result.should_retire:
        from agent.codex_runtime import _close_codex_session
        _close_codex_session(agent)
    if failed:
        with contextlib.suppress(Exception):
            agent._emit_warning(f"⚠ Codex app-server compaction failed: {result.error}")
        # The transcript is returned unchanged, so the session is still over
        # threshold. Without a brake the next turn retries immediately.
        _record_codex_compaction_failure(agent, str(result.error or "compaction interrupted"))
        _record("failed", "codex_compaction_failed")
        return messages, _existing_system_prompt(agent, system_message)
    with _swallow('codex compaction bookkeeping failed', exc_info=True):
        from agent.codex_runtime import _record_codex_app_server_compaction, _record_codex_app_server_usage
        _record_codex_app_server_compaction(agent, result, approx_tokens=approx_tokens, force=True)
        # A compact-only turn sampled no request on the compacted thread: its reading is the old history's
        # price or codex's post-install estimate (inputTokens=0). Account it, but leave the verdict to the
        # next real turn; only a ContextEngine declares update_from_response.
        if isinstance(agent.context_compressor, ContextEngine):
            _record_codex_app_server_usage(agent, result, messages=messages, adjudicate=False)
    _reset_read_dedup_caches(task_id, session_id=agent.session_id or "", agent=agent)
    _codex_logger.info(
        "codex app-server compaction done: session=%s thread=%s turn=%s", _sid,
        result.thread_id or "", result.turn_id or "",
    )
    existing_prompt = _existing_system_prompt(agent, system_message)
    _record("committed", None, method="provider")
    # Terminal edge only on success — failure/interrupt paths above return
    # without it, matching the main compress_context() gating.
    _emit_compaction_done(agent)
    return messages, existing_prompt
