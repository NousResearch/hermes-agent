"""Per-request image COUNT ceilings (vLLM ``--limit-mm-per-prompt``, SGLang, DeepInfra 8, Fireworks 60,
DashScope 250 data-URIs, OpenAI-compatible gateways at 30).

A count rejection fails byte-identically on every resend, and history only grows, so without help one
such 400 locks the session for good. Recovery records the ceiling the provider stated (or half the
rejected count when it states none) per ``(provider, model)``; from then on every request for that
route drops its OLDEST images from the per-call copy before sending. History keeps the pixels, and the
newest user message is never touched (that is what the user just asked about). Retirement goes through
the shared step function so the cached prefix moves in batches, never once per new image.

Port of MiniMax-AI/minimax-code#431 (request-level image cap + deterministic rejection), learned from
the rejection instead of configured per model.
"""

from __future__ import annotations

import re
from typing import Any, Optional

# Imported by agent.error_classifier, so the module top stays stdlib-only; the stripping helpers
# import their compressor/turn dependencies inside the functions that use them.

# A stated ceiling outside this band is a misparse (a byte size, a request id), not an image count.
_SANE_LIMIT = range(1, 1001)

# A COUNT word ("image", "images", "image(s)") NOT followed by a size/page/token/pixel noun: "too many
# images" is a count, "number of image tokens" / "PDF pages" / "image exceeds 10 MB" are not.
_IMG = r"images?(?:\(s\))?\b(?!\s*(?:pages?|tokens?|pixels?|px|bytes?|patch|generation|size|dimension))"

# One rule: the body states that the request carries more images (or media items) than allowed.
# Corpus: vLLM, SGLang, Ollama, DeepInfra, Fireworks, DashScope, plus the hosted wordings collected
# from hosted gateways (tests/agent/test_too_many_images_recovery.py replays all of them).
IMAGE_COUNT_LIMIT_RE = re.compile("|".join((
    rf"\btoo many {_IMG}",
    r"\btoo much media\b",
    rf"\b{_IMG}\s+count\b.{{0,12}}\bexceeds?\b",
    rf"\brequest contains \d+ {_IMG}.{{0,4}}exceeding",
    rf"\bnumber of (?:the )?(?:input )?{_IMG}.{{0,20}}\bexceeds?\b.{{0,25}}\b(?:max(?:imum)?|limit)\b",
    rf"\bmax(?:imum)? (?:allowed )?(?:number|count) of {_IMG}",
    rf"\b(?:at most|no more than) \d+ (?:new )?{_IMG}",
    rf"\b{_IMG} exceed(?:s|ed)? the api limit\b",
    rf"\ba request may include (?:one|\d+) {_IMG}",
    rf"\b\d+ {_IMG} may be provided in one prompt",
    rf"\bonly supports? (?:one|\d+) {_IMG}",  # Ollama "this model only supports one image while more than one ..."
    r"\bdata-uri per request\b",  # DashScope counts data-URIs and never says "image"
    r"\btoo_many_images\b",
)))

# Ordered most-specific first; group 1 is always the ceiling, never the rejected count.
_LIMIT_PATTERNS = tuple(re.compile(p) for p in (
    r"(?:at most|no more than|only supports?)\s+(\d+)\s+(?:new )?image",  # vLLM / "at most 4 new images per turn"
    r"max(?:imum)?(?: allowed)? of\s+(\d+)",  # "exceeding the maximum of 50", "maximum allowed of 20"
    r"max(?:imum)? number of images\s*\((\d+)\)",  # "Exceeded maximum number of images (50)"
    r"\(max(?:imum)?:?\s*(\d+)\)",  # "(max 32)", "(max: 100)"
    r"\bmax\s+(\d+)\s+images",  # "max 600 images per request, got 601"
    r"exceeds (?:the )?limit\s*\(?(\d+)",  # SGLang "exceeds limit 2", "exceeds the limit (50)"
    r"number of images[^\d]*?\bto\s+(\d+)",  # Fireworks "...limit the number of images per conversation to 60"
    r"data-uri per request:\s*(\d+)",  # DashScope "Exceeded limit on max data-uri per request: 250"
    r">\s*(\d+)",  # "in request: 31 > 30", "102 images > 100", "104 + 1 > 100"
))


def image_count_limit_from_error(error: Exception) -> Optional[int]:
    """The per-request image ceiling a count rejection states, or None when it names no usable number."""
    parts = []
    for value in (error, getattr(error, "message", None), getattr(error, "body", None)):
        if value:
            parts.append(str(value))
    text = re.sub(r"\bone (?=(?:new )?image)", "1 ", " ".join(parts).lower())
    for pattern in _LIMIT_PATTERNS:
        match = pattern.search(text)
        if match and int(match.group(1)) in _SANE_LIMIT:
            return int(match.group(1))
    return None


def _image_count(content: Any) -> int:
    from agent.context_compressor import _is_image_part, _tool_result_parts  # health: allow PLC0415 -- classifier imports this module

    parts = _tool_result_parts(content)
    return sum(1 for p in parts if _is_image_part(p)) if isinstance(parts, list) else 0


def _without_images(msg: dict[str, Any], limit: int) -> Optional[dict[str, Any]]:
    """Copy of ``msg`` with its image parts replaced by a note; None when it carries none."""
    from agent.context_compressor import _replace_image_parts, _rewritten, _strip_images_from_tool_msg  # health: allow PLC0415 -- classifier imports this module

    if msg.get("role") == "tool":
        return _strip_images_from_tool_msg(msg)
    stripped = _replace_image_parts(
        msg.get("content"), f"[Earlier image omitted: this provider accepts at most {limit} images per request]"
    )
    return None if stripped is None else _rewritten(msg, stripped)


def strip_images_to_count_limit(
    api_messages: list[dict[str, Any]], limit: int, boundary: Optional[dict[str, int]] = None
) -> int:
    """Retire the oldest image-bearing rows of the per-call copy until at most ``limit`` images remain.

    The newest user message is reserved wherever it sits (after a tool round it precedes the
    assistant/tool rows). Returns how many images were removed; 0 when the request already fits or
    when the reserved message alone exceeds the ceiling (no retirement can help — the caller surfaces
    the rejection). Rows are replaced, never mutated, so history sharing the row dicts is untouched.

    ``boundary`` is the route's retirement record (``retired`` oldest carriers out of ``seen``). While
    history only grows the boundary never moves back, so a text-only turn followed by an image turn
    cannot bring an older image back and rewrite the cached prefix. A shorter carrier list (history
    was compacted) starts a fresh boundary.
    """
    from agent.image_eviction_policy import outbound_image_retire_count  # health: allow PLC0415 -- classifier imports this module

    latest_user = next(
        (i for i in range(len(api_messages) - 1, -1, -1)
         if isinstance(api_messages[i], dict) and api_messages[i].get("role") == "user"),
        -1,
    )
    reserved = _image_count(api_messages[latest_user].get("content")) if latest_user >= 0 else 0
    if reserved > limit:
        return 0
    carriers = [
        (i, n) for i in range(len(api_messages) - 1, -1, -1)
        if i != latest_user and isinstance(api_messages[i], dict)
        and (n := _image_count(api_messages[i].get("content")))
    ]
    retire = outbound_image_retire_count([n for _, n in carriers], reserved, limit=limit, floor=0)
    if boundary is not None:
        if len(carriers) >= boundary.get("seen", 0):
            retire = max(retire, min(boundary.get("retired", 0), len(carriers)))
        boundary.update(retired=retire, seen=len(carriers))
    removed = 0
    for i, n in carriers[len(carriers) - retire:]:
        new_msg = _without_images(api_messages[i], limit)
        if new_msg is not None:
            api_messages[i] = new_msg
            removed += n
    return removed


def _cap_route_images(agent: Any, key: Any, api_messages: list[dict[str, Any]], limit: int) -> int:
    """Apply ``limit`` to this request with the route's own retirement boundary. When the newest tool
    screenshot is among the dropped ones the model never saw it, so the next identical capture must be
    delivered again instead of answered "screen unchanged" (same rule as ``strip_request_images``)."""
    from agent.vision_message_prep import _reset_computer_use_dedup  # health: allow PLC0415 -- classifier imports this module

    newest_shot = next(
        (i for i in range(len(api_messages) - 1, -1, -1)
         if isinstance(api_messages[i], dict) and api_messages[i].get("role") == "tool"
         and _image_count(api_messages[i].get("content"))),
        None,
    )
    boundary = vars(agent).setdefault("_image_count_boundaries", {}).setdefault(key, {})
    removed = strip_images_to_count_limit(api_messages, limit, boundary)
    if newest_shot is not None and not _image_count(api_messages[newest_shot].get("content")):
        _reset_computer_use_dedup(agent)
    return removed


def apply_learned_image_count_limit(agent: Any, api_messages: Any) -> int:
    """Send-path cap for a route that already rejected an image count this session."""
    from agent.vision_message_prep import _provider_model_key  # health: allow PLC0415 -- classifier imports this module

    key = _provider_model_key(agent)
    limit = getattr(agent, "_image_count_limits", {}).get(key)
    if limit is None or not isinstance(api_messages, list):
        return 0
    return _cap_route_images(agent, key, api_messages, limit)


def learn_image_count_limit(agent: Any, api_error: Exception, api_messages: Any) -> tuple[int, int]:
    """Record the route's ceiling from a count rejection and apply it to this attempt's copy.

    Returns ``(removed, limit)``; nothing is recorded when nothing could be removed, so a rejection
    the newest message causes on its own is not mistaken for a learnable ceiling. A body that states
    no ceiling gets a guess (half of what was sent) that never goes below the newest message's own
    images: that message is the one thing that must fit, so retiring older ones is tried first.
    """
    from agent.vision_message_prep import _provider_model_key  # health: allow PLC0415 -- classifier imports this module

    if not isinstance(api_messages, list):
        return 0, 0
    key = _provider_model_key(agent)
    limit = image_count_limit_from_error(api_error)
    if limit is None:
        latest = next((m for m in reversed(api_messages) if isinstance(m, dict) and m.get("role") == "user"), {})
        sent = sum(_image_count(m.get("content")) for m in api_messages if isinstance(m, dict))
        limit = max(1, sent // 2, _image_count(latest.get("content")))
    removed = _cap_route_images(agent, key, api_messages, limit)
    if removed:
        limits = vars(agent).setdefault("_image_count_limits", {})  # per agent, so per session
        limits[key] = min(limit, limits.get(key, limit))
    return removed, limit
