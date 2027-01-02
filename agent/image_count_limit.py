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
from dataclasses import dataclass, field
from typing import Any, Optional

# Imported by agent.error_classifier, so the module top stays stdlib-only; the stripping helpers
# import their compressor/turn dependencies inside the functions that use them.

# A stated ceiling outside this band is a misparse (a byte size, a request id), not an image count.
# Zero is real: vLLM answers "At most 0 image(s) ..." when images are switched off.
_SANE_LIMIT = range(1001)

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


# Fixed text: these rows sit in the cached prefix, so a note that follows the request's state (which images
# are reserved now, a ceiling guessed lower later) would rewrite old rows on every such change.
_IMAGE_NOTE = "[Earlier image omitted: this provider limits how many images one request may carry]"
_SHOT_NOTE = ("[Screenshot omitted: this provider limits how many images one request may carry, and the user's newest "
              "images come first. If they fill the limit, another capture is omitted too]")


def _row_images(msg: Any) -> tuple[int, ...]:
    """Identity of each image a row carries, in order (a string's hash is cached, so re-reading is cheap)."""
    from agent.compaction.media import _is_image_part, _tool_result_parts  # health: allow PLC0415 -- classifier imports this module

    parts = _tool_result_parts(msg.get("content")) if isinstance(msg, dict) else None
    keys = []
    for part in parts if isinstance(parts, list) else ():
        if _is_image_part(part):
            image = part.get("image_url") or part.get("source")
            url = (image.get("url") or image.get("data")) if isinstance(image, dict) else image
            keys.append(hash(url if isinstance(url, str) else repr(part)))
    return tuple(keys)


def _latest_user_index(api_messages: list[dict[str, Any]]) -> int:
    """The newest row the user really sent, or -1. Hermes writes user-role rows of its own mid-turn
    (continuation nudges, the iteration-limit request); they must not take the upload's reserved place."""
    from agent.compaction._scaffolding import is_user_role_scaffolding  # health: allow PLC0415 -- classifier imports this module

    return next(
        (i for i in range(len(api_messages) - 1, -1, -1)
         if isinstance(api_messages[i], dict) and api_messages[i].get("role") == "user"
         and not is_user_role_scaffolding(api_messages[i])),
        -1,
    )


def _without_images(msg: dict[str, Any], note: str) -> Optional[dict[str, Any]]:
    """Copy of ``msg`` with its image parts replaced by ``note``; None when it carries none."""
    from agent.compaction.media import _replace_image_parts, _rewritten  # health: allow PLC0415 -- classifier imports this module

    content = msg.get("content")
    if isinstance(content, dict) and content.get("_multimodal"):
        return _rewritten(msg, f"{note} {str(content.get('text_summary') or '')[:200]}".rstrip())
    stripped = _replace_image_parts(content, note)
    return None if stripped is None else _rewritten(msg, stripped)


@dataclass
class _Boundary:
    """What a route's last request retired: every image row it had, in order, and which of them went."""

    rows: list[tuple[int, ...]] = field(default_factory=list)
    retired: frozenset[int] = frozenset()  # positions in ``rows``


def strip_images_to_count_limit(
    api_messages: list[dict[str, Any]], limit: int, boundary: Optional[_Boundary] = None
) -> int:
    """Retire the oldest image-bearing rows of the per-call copy until at most ``limit`` images remain.

    The newest real user message is reserved wherever it sits (after a tool round it precedes the
    assistant/tool rows). Returns how many images were removed; 0 when the request already fits or
    when the reserved message alone exceeds the ceiling (no retirement can help — the caller surfaces
    the rejection). Rows are replaced, never mutated, so history sharing the row dicts is untouched.

    ``boundary`` keeps what this route already retired while history only grows, so a text-only turn
    followed by an image turn cannot bring an older image back and rewrite the cached prefix. It holds
    only while its images are still the first ones of this request: an undo, an edit, a compaction or
    another session starts fresh, or an image that fits would be dropped.
    """
    from agent.image_eviction_policy import outbound_image_retire_count, tool_rounds  # health: allow PLC0415 -- classifier imports this module

    latest_user = _latest_user_index(api_messages)
    images = [(i, keys) for i, m in enumerate(api_messages) if (keys := _row_images(m))]
    rows = [keys for _, keys in images]
    reserved = sum(len(keys) for i, keys in images if i == latest_user)
    if reserved > limit:
        return 0
    carriers = [pos for pos, (i, _) in enumerate(images) if i != latest_user]  # oldest first
    held: set[int] = set()
    if boundary is not None:
        if sum(map(len, rows)) <= limit and rows == [
                keys for pos, keys in enumerate(boundary.rows) if pos not in boundary.retired]:
            return 0  # a retry of the copy this boundary already trimmed: keep the full record
        if boundary.rows == rows[: len(boundary.rows)]:
            held = set(boundary.retired.intersection(carriers))
    # Only images still in the request count: a dropped screenshot already made room for the upload before it.
    live = [pos for pos in carriers if pos not in held]
    count = outbound_image_retire_count(
        [len(rows[pos]) for pos in reversed(live)], reserved, limit=limit, floor=0,
        carrier_rounds_newest_first=tool_rounds(api_messages, [images[pos][0] for pos in reversed(live)]),
    )
    retired = held.union(live[:count])
    if boundary is not None:
        boundary.rows, boundary.retired = rows, frozenset(retired)
    removed = 0
    for pos in retired:
        i, keys = images[pos]
        new_msg = _without_images(api_messages[i], _SHOT_NOTE if api_messages[i].get("role") == "tool" else _IMAGE_NOTE)
        if new_msg is not None:
            api_messages[i] = new_msg
            removed += len(keys)
    return removed


def _cap_route_images(agent: Any, key: Any, api_messages: list[dict[str, Any]], limit: int) -> int:
    """Apply ``limit`` to this request with the route's own retirement boundary. When the newest tool
    screenshot is among the dropped ones the model never saw it, so the next identical capture must be
    delivered again instead of answered "screen unchanged" (same rule as ``strip_request_images``).
    Not while the user's own images fill the ceiling: that capture would only be dropped again."""
    from agent.vision_message_prep import _reset_computer_use_dedup  # health: allow PLC0415 -- classifier imports this module

    newest_shot = next(
        (i for i in range(len(api_messages) - 1, -1, -1)
         if isinstance(api_messages[i], dict) and api_messages[i].get("role") == "tool" and _row_images(api_messages[i])),
        None,
    )
    latest_user = _latest_user_index(api_messages)
    has_room = latest_user < 0 or len(_row_images(api_messages[latest_user])) < limit
    boundary = vars(agent).setdefault("_image_count_boundaries", {}).setdefault(key, _Boundary())
    removed = strip_images_to_count_limit(api_messages, limit, boundary)
    if has_room and newest_shot is not None and not _row_images(api_messages[newest_shot]):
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
        latest_user = _latest_user_index(api_messages)
        newest = len(_row_images(api_messages[latest_user])) if latest_user >= 0 else 0
        limit = max(1, sum(len(_row_images(m)) for m in api_messages) // 2, newest)
    removed = _cap_route_images(agent, key, api_messages, limit)
    if removed:
        limits = vars(agent).setdefault("_image_count_limits", {})  # per agent, so per session
        limits[key] = min(limit, limits.get(key, limit))
    return removed, limit


def recover_image_count_rejection(agent: Any, api_error: Exception, retry: Any, api_messages: Any) -> bool:
    """One rung of the turn's recovery: learn the ceiling, drop the oldest images from this attempt, retry."""
    if retry.too_many_images_retry_attempted:
        return False
    removed, limit = learn_image_count_limit(agent, api_error, api_messages)
    # An unstated ceiling is guessed lower on every rejection; each retry drops an image, so this ends.
    retry.too_many_images_retry_attempted = not removed or image_count_limit_from_error(api_error) is not None
    if removed:
        agent._vprint(
            f"{agent.log_prefix}📐 Provider accepts at most {limit} images per request — "
            f"omitted {removed} older image(s) and retrying...", force=True, diagnostic=True)
    return bool(removed)
