"""Image handling for compaction and request recovery: stripping, eviction and shrinking.

Pure message-content transforms with no LLM or durable-store dependencies.

Compaction and send-path eviction:
- ``_strip_historical_media``: compaction-time keep-newest image policy over transcript rows.
- ``_retire_stale_tool_result_images``: in-place compaction retirement of older tool images.
- ``evict_stale_outbound_tool_images``: send-path per-request eviction on cloned ``api_messages``.
- ``_summary_part_text`` / ``_image_part_label``: summarizer-facing labels for multimodal parts.

Image-too-large / HTTP 413 recovery (reached through the agent's
``_try_shrink_image_parts_in_messages`` and the error classifier's size check):
- ``try_shrink_image_parts_in_messages``: copy-on-write re-encode of oversized inline images.
- ``compute_payload_image_target_bytes`` / ``parse_payload_limit_bytes``: 413 per-image budget.
- ``record_shrunk_image_replacements`` / ``apply_cached_image_shrinks``: route-scoped reuse of
  shrunk bytes across tool-loop iterations without mutating canonical history.

Also re-exports the per-image token cost (``agent.compaction.context_accounting``), priced by the provider.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import logging
import importlib
import re
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Optional

from agent.image_eviction_policy import (
    images_all_within_many_image_limit,
    latched_retire_count,
    outbound_image_retire_count,
)
from session_rules.turns import _IMAGE_PART_TYPES, drop_stale_api_content

logger = logging.getLogger(__name__)

_MAX_KEEP_TOOL_IMAGES = 3

# 4 MB leaves headroom under Anthropic's 5 MB; shrinking loses quality but only
# runs after a confirmed provider rejection, so the alternative is failure.
_IMAGE_SHRINK_TARGET_BYTES = 4 * 1024 * 1024
_MIN_413_IMAGE_BYTES = 256 * 1024
_MIN_413_PER_IMAGE_BYTES = 128 * 1024
_DEFAULT_413_TOTAL_IMAGE_BUDGET = 4 * 1024 * 1024
_AGGRESSIVE_413_TOTAL_IMAGE_BUDGET = 1536 * 1024
_CROSSED_CAP_MIN_PER_IMAGE_BYTES = 16 * 1024
_PAYLOAD_LIMIT_MIN_BYTES = 64 * 1024
_PAYLOAD_LIMIT_MAX_BYTES = 512 * 1024 * 1024
_SHRUNK_IMAGE_CACHE_MAX = 32
# By the unit's first letter: ``KB`` and ``KiB`` count alike.
_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {"b": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3}
_BYTE_SIZE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(bytes?|kib|kb|mib|mb|gib|gb)\b", re.IGNORECASE)
_IMAGE_SUFFIX_BY_MIME: dict[str, str] = {
    "image/png": ".png", "image/gif": ".gif", "image/webp": ".webp", "image/jpeg": ".jpg", "image/jpg": ".jpg",
    "image/bmp": ".bmp",
}
_URL_IMAGE_PART_TYPES = frozenset({"image_url", "input_image"})

_RouteKey = tuple[str, str, str]
_ShrinkCacheKey = tuple[_RouteKey, str]
_ShrinkCache = OrderedDict[_ShrinkCacheKey, str]
_PartRewrite = Callable[[dict[str, Any], str], Optional[dict[str, Any]]]


# ---------------------------------------------------------------------------
# Image-part primitives shared by every policy below
# ---------------------------------------------------------------------------


def _is_image_part(part: Any) -> bool:
    """True if ``part`` is an image block (``image_url``, ``input_image``, or ``image``).

    Membership is gated on ``str`` because tool results carry arbitrary JSON: a JSON-Schema union such
    as ``{"type": ["string", "null"]}`` hashes a list here and raises ``TypeError``, which escapes
    compression's error handling and leaves an over-limit session permanently uncompressed (#107628).
    """
    ptype = part.get("type") if isinstance(part, dict) else None
    return isinstance(ptype, str) and ptype in _IMAGE_PART_TYPES


def _image_url_field(part: dict[str, Any]) -> Any:
    """URL carried by an OpenAI-style ``image_url`` field (``{"url": ...}`` dict or bare value)."""
    image_value = part.get("image_url")
    return image_value.get("url") if isinstance(image_value, dict) else image_value


def _content_has_images(content: Any) -> bool:
    """True if a message's ``content`` is a multimodal list with image parts."""
    return isinstance(content, list) and any(_is_image_part(p) for p in content)


def _replace_image_parts(parts: Any, placeholder: str) -> Optional[list[Any]]:
    """New parts list with every image part replaced by a text placeholder; None if no images."""
    if not _content_has_images(parts):
        return None
    return [{"type": "text", "text": placeholder} if _is_image_part(p) else p for p in parts]


def _tool_result_parts(content: Any) -> Any:
    """Part list of a tool-result body, unwrapping the ``_multimodal`` envelope."""
    return content.get("content") if isinstance(content, dict) and content.get("_multimodal") else content


def _rebuilt_row_parts(content: Any) -> Optional[list[tuple[str, Any]]]:
    """Parts of a tool row rebuilt from the session DB as text whose images ``agent.image_replay``
    re-attaches on the wire; ``None`` for any other content."""
    if not isinstance(content, str) or "[screenshot" not in content:
        return None
    from agent.image_replay import _split_rebuilt_row
    return _split_rebuilt_row(content)


def _tool_content_has_images(content: Any) -> bool:
    """True when a tool-result body (part list, ``_multimodal`` envelope or rebuilt text row) carries images."""
    return _content_has_images(_tool_result_parts(content)) or _rebuilt_row_parts(content) is not None


def _rewritten(msg: dict[str, Any], content: Any) -> dict[str, Any]:
    """Copy of ``msg`` carrying ``content``; drops the stale ``api_content`` sidecar so replay can't resend it."""
    new_msg = {**msg, "content": content}
    drop_stale_api_content(new_msg)
    return new_msg


# ---------------------------------------------------------------------------
# Compaction-time stripping and send-path eviction
# ---------------------------------------------------------------------------


def _strip_images_from_tool_msg(msg: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Copy of a tool message with image payloads replaced (stale ``api_content`` dropped); ``None`` if nothing to strip."""
    content = msg.get("content")
    if isinstance(content, dict) and content.get("_multimodal"):
        summary = content.get("text_summary") or "[screenshot removed to save context]"
        return _rewritten(msg, f"[screenshot removed] {str(summary)[:200]}")
    if (rebuilt := _rebuilt_row_parts(content)) is not None:
        # Without its marker line the saved path no longer pairs, so later turns leave the row as text.
        return _rewritten(msg, "\n".join(
            value if kind == "text" else "[screenshot removed to save context]" for kind, value in rebuilt))
    stripped = _replace_image_parts(content, "[screenshot removed to save context]")
    return None if stripped is None else _rewritten(msg, stripped)


def _retire_stale_tool_result_images(
    result: list[dict[str, Any]], keep_newest: int = _MAX_KEEP_TOOL_IMAGES, spared: range = range(0),
) -> int:
    """Replace image payloads on older tool results with text placeholders.

    Keeps the newest ``keep_newest`` image-bearing tool messages and any spared pending round;
    spared images still count toward the newest window. User uploads are untouched. Mutates
    ``result`` in place; returns the number of messages rewritten.
    """
    seen = pruned = 0
    for i in range(len(result) - 1, -1, -1):
        msg = result[i]
        if not isinstance(msg, dict) or msg.get("role") != "tool" or not _tool_content_has_images(msg.get("content")):
            continue
        seen += 1
        if seen <= max(keep_newest, 0) or i in spared:
            continue
        new_msg = _strip_images_from_tool_msg(msg)
        if new_msg is not None:
            result[i] = new_msg
            pruned += 1
    return pruned


def _image_payload(msg: dict[str, Any]) -> list[str]:
    """Data URL / base64 string of each image block in a message (``""`` when unmeasurable)."""

    def payload(part: dict[str, Any]) -> str:
        source = part.get("source")
        data = _image_url_field(part) or (source.get("data") if isinstance(source, dict) else None)
        return data if isinstance(data, str) else ""

    parts = _tool_result_parts(msg.get("content"))
    return [payload(p) for p in parts if _is_image_part(p)] if isinstance(parts, list) else []


def evict_stale_outbound_tool_images(
    api_messages: list[dict[str, Any]], retired_ids: Optional[set[str]] = None,
) -> int:
    """Drop stale screenshot/vision payloads from the per-call API copy.

    Call this on the cloned ``api_messages`` list after sanitization — never pass persisted
    history. User uploads are reserved against the ceiling but never rewritten.
    """
    carriers: list[tuple[int, list[str]]] = []  # (index, image sources), newest first
    reserved: list[str] = []
    for i in range(len(api_messages) - 1, -1, -1):
        msg = api_messages[i]
        sources = _image_payload(msg) if isinstance(msg, dict) else []
        if sources and msg.get("role") == "tool":
            carriers.append((i, sources))
        else:
            reserved.extend(sources)
    retire = outbound_image_retire_count(
        [len(sources) for _, sources in carriers],
        len(reserved),
        carrier_bytes_newest_first=[sum(map(len, sources)) for _, sources in carriers],
        reserved_bytes=sum(map(len, reserved)),
        many_image_safe=images_all_within_many_image_limit([*reserved, *(x for _, ss in carriers for x in ss)]),
    )
    retire = latched_retire_count(retire, [api_messages[i].get("tool_call_id") for i, _ in carriers], retired_ids)
    pruned = 0
    for i, _ in carriers[len(carriers) - retire:]:
        new_msg = _strip_images_from_tool_msg(api_messages[i])
        if new_msg is not None:
            api_messages[i] = new_msg
            pruned += 1
    return pruned


def _strip_historical_media(messages: list[dict[str, Any]], spared: range = range(0)) -> list[dict[str, Any]]:
    """Replace image parts in older messages with placeholder text.

    Rule 1: strip everything before the newest image-bearing user message.
    Rule 1b: the opening attachment ages out once a newer tool image exists.
    Rule 2: keep only the newest tool-result image, except tool results in a spared pending round.
    Unchanged list when nothing applies; input never mutated.
    """

    def _newest(role: str, has_images: Callable[[Any], bool]) -> int:
        return next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], dict)
                     and messages[i].get("role") == role and has_images(messages[i].get("content"))), -1)

    anchor = _newest("user", _content_has_images)
    tool_anchor = _newest("tool", _tool_content_has_images)

    def _stripped(i: int, msg: Any) -> Any:
        """*msg*, or its copy without images when it is stale and has any."""
        if not isinstance(msg, dict) or i in spared:
            return msg
        is_tool = msg.get("role") == "tool"
        if not (i < anchor or (i == anchor == 0 and tool_anchor > 0) or (is_tool and i != tool_anchor)):
            return msg
        content = msg.get("content")
        if is_tool and not isinstance(content, list):
            return (_strip_images_from_tool_msg(msg) if _tool_content_has_images(content) else None) or msg
        stripped = _replace_image_parts(content, "[Attached image — stripped after compression]")
        return msg if stripped is None else _rewritten(msg, stripped)

    result = [_stripped(i, msg) for i, msg in enumerate(messages)]
    return messages if all(new is old for new, old in zip(result, messages)) else result


def _image_part_label(part: dict[str, Any]) -> str:
    """Short summarizer label for an image part: http(s) URLs kept as a handle, ``data:`` URLs collapse to ``[image]``."""
    url = _image_url_field(part) if isinstance(part.get("image_url"), (dict, str)) else part.get("url")
    return f"[image: {url}]" if isinstance(url, str) and url.startswith(("http://", "https://")) else "[image]"


def _summary_part_text(part: Any) -> str:
    """Summarizer-facing text of one content part; non-text parts keep a marker so content is known to exist."""
    if isinstance(part, str):
        return part
    ptype = part.get("type")
    if ptype == "text":
        return part.get("text", "")
    # Same non-scalar ``type`` hazard as ``_is_image_part``: check the value before hashing it.
    if isinstance(ptype, str) and ptype in _IMAGE_PART_TYPES:
        return _image_part_label(part)
    return f"[{ptype or 'attachment'}]"


# ---------------------------------------------------------------------------
# Inline data-URL access (OpenAI ``image_url`` / Anthropic base64 ``source``)
# ---------------------------------------------------------------------------


def _data_url_mime(header: str, default: str = "image/jpeg") -> str:
    """``image/*`` mime from a ``data:`` URL header, else ``default``."""
    candidate = header.removeprefix("data:").split(";", 1)[0].strip()
    return candidate if header.startswith("data:") and candidate.startswith("image/") else default


def _source_to_data_url(source: Any) -> Optional[str]:
    """Anthropic ``{"type": "base64", ...}`` image source → data URL, else None."""
    if not isinstance(source, dict) or source.get("type") != "base64":
        return None
    data = source.get("data")
    if not isinstance(data, str) or not data:
        return None
    media_type = str(source.get("media_type") or "image/jpeg").strip()
    return f"data:{media_type if media_type.startswith('image/') else 'image/jpeg'};base64,{data}"


def _extract_part_data_url(part: Any) -> Optional[str]:
    """Inline ``data:`` URL carried by an Anthropic or OpenAI image part, else None."""
    ptype = part.get("type") if isinstance(part, dict) else None
    if not isinstance(ptype, str):
        return None
    if ptype == "image":
        url = _source_to_data_url(part.get("source"))
    else:
        url = _image_url_field(part) if ptype in _URL_IMAGE_PART_TYPES else None
    return url if isinstance(url, str) and url.startswith("data:") else None


def _replace_part_data_url(part: dict[str, Any], new_url: str) -> Optional[dict[str, Any]]:
    """Return a replacement part holding ``new_url``, or None if unsupported. Copy-on-write down to the source:
    parts may be shared with the persistent history, which must keep the original image."""
    match part:
        case {"type": "image", "source": dict() as source}:
            header, _, data = new_url.partition(",")
            return {**part, "source": {**source, "type": "base64", "media_type": _data_url_mime(header), "data": data}}
        case {"type": "image_url" | "input_image", "image_url": dict() as image}:
            return {**part, "image_url": {**image, "url": new_url}}
        case {"type": "image_url" | "input_image", "image_url": str()}:
            return {**part, "image_url": new_url}
        case _:
            return None


def _iter_data_url_parts(api_messages: Optional[list[Any]]) -> Iterator[tuple[int, int, str]]:
    """Yield ``(msg_idx, part_idx, url)`` for every inline ``data:`` image part."""
    for msg_idx, msg in enumerate(api_messages or ()):
        content = msg.get("content") if isinstance(msg, dict) else None
        for part_idx, part in enumerate(content if isinstance(content, list) else ()):
            if (url := _extract_part_data_url(part)) is not None:
                yield msg_idx, part_idx, url


def _rewrite_data_url_parts(api_messages: list[Any], rewrite: _PartRewrite) -> int:
    """Apply ``rewrite(part, url)`` to every inline ``data:`` image part, copy-on-write.

    Part/source dicts can alias stored history, so a replaced part lands in a NEW content list
    reassigned onto the per-call message. Returns how many parts were replaced.
    """
    replaced = 0
    for msg in api_messages:  # one message at a time: the same dict listed twice is seen as already rewritten
        new_parts = {i: new for _, i, url in _iter_data_url_parts([msg]) if (new := rewrite(msg["content"][i], url)) is not None}
        if new_parts:
            msg["content"] = [new_parts.get(i, part) for i, part in enumerate(msg["content"])]
            replaced += len(new_parts)
    return replaced


# ---------------------------------------------------------------------------
# HTTP 413 budget
# ---------------------------------------------------------------------------


def parse_payload_limit_bytes(error_msg: str) -> Optional[int]:
    """Parse a provider-declared HTTP body byte cap from a 413 error string, or None.

    When a message states both the sent size and the cap (e.g. ``"18.5 MB exceeds 10 MB"``),
    the smaller valid size is the cap because 413 fires only when ``sent > cap``.
    """
    if not isinstance(error_msg, str):
        return None
    sizes = (int(float(num) * _BYTE_UNIT_MULTIPLIERS[unit[0].lower()]) for num, unit in _BYTE_SIZE_RE.findall(error_msg))
    return min((size for size in sizes if _PAYLOAD_LIMIT_MIN_BYTES <= size <= _PAYLOAD_LIMIT_MAX_BYTES), default=None)


def _water_fill_per_image_budget(
    lengths: list[int],
    total_budget: int,
    *,
    min_per_image: int = _MIN_413_PER_IMAGE_BYTES,
) -> Optional[int]:
    """Per-image ceiling that fits ``lengths`` within ``total_budget`` without taxing small parts."""
    remaining = total_budget
    for count, size in zip(range(len(lengths), 0, -1), sorted(lengths)):
        share = remaining // count
        if size > share:
            target = max(min_per_image, min(_IMAGE_SHRINK_TARGET_BYTES, share))
            return target if max(lengths) > target else None
        remaining -= size
    return None


def compute_payload_image_target_bytes(
    api_messages: list[Any],
    *,
    total_serialized_bytes: int,
    error_msg: str = "",
    aggressive: bool = False,
) -> Optional[int]:
    """Compute a per-image byte budget for HTTP 413 shrink recovery, or None when images
    are not a meaningful contributor to the oversized request."""
    lengths = [len(url) for _, _, url in _iter_data_url_parts(api_messages)]
    if not lengths:
        return None
    total_img = sum(lengths)
    limit = parse_payload_limit_bytes(error_msg)
    # Even a small image can push a turn over a declared body cap; only apply the small-image
    # shortcuts when removing images wouldn't bring the serialized body back below the limit.
    crosses_cap = limit is not None and total_serialized_bytes - total_img < limit <= total_serialized_bytes
    if not crosses_cap and (
        total_img < _MIN_413_IMAGE_BYTES
        or (total_img < 1024 * 1024 and total_img < total_serialized_bytes * 0.15)
    ):
        return None
    budget = (min(_AGGRESSIVE_413_TOTAL_IMAGE_BUDGET, int(total_img * 0.40)) if aggressive
              else min(_DEFAULT_413_TOTAL_IMAGE_BUDGET, int(total_img * 0.45)))
    if limit is None:
        return _water_fill_per_image_budget(lengths, budget)
    non_image = max(0, total_serialized_bytes - total_img)
    # Reserve 30% of the declared body limit for system prompt, tool schemas and JSON framing.
    safe_body = int(limit * 0.70)
    # Only skip shrinking when non-image bytes alone already reach the declared cap (not merely
    # the 70% heuristic margin) while images fit comfortably on their own: when safe_body <=
    # non_image < limit, shrinking the image can still fit the request under the limit.
    if non_image >= limit and total_img < safe_body:
        return None
    if aggressive:
        room = int((limit - non_image) * 0.60)
        has_room = limit > non_image
    else:
        room = safe_body - non_image if non_image < safe_body else int((limit - non_image) * 0.85)
        has_room = room > 0
    min_per_image = _MIN_413_PER_IMAGE_BYTES
    if crosses_cap and has_room:
        min_per_image = min(min_per_image, max(_CROSSED_CAP_MIN_PER_IMAGE_BYTES, room // len(lengths)))
    if not aggressive:
        budget = min(max(min_per_image * len(lengths), room), int(total_img * 0.65))
    return _water_fill_per_image_budget(lengths, budget, min_per_image=min_per_image)


# ---------------------------------------------------------------------------
# Route-scoped shrink cache
# ---------------------------------------------------------------------------


def snapshot_image_urls(api_messages: list[Any]) -> dict[tuple[int, int], str]:
    """Capture ``{(msg_idx, part_idx): data_url}`` before a shrink pass."""
    return {(m_idx, p_idx): url for m_idx, p_idx, url in _iter_data_url_parts(api_messages)}


def collect_image_url_replacements(before: dict[tuple[int, int], str], api_messages: list[Any]) -> dict[str, str]:
    """Map ``original_url -> new_url`` for every inline image part replaced since ``before``."""
    after = snapshot_image_urls(api_messages)
    return {before[at]: url for at, url in after.items() if before.get(at) and before[at] != url}


def _route_cache_key(agent: Any) -> _RouteKey:
    return (
        str(agent.provider or "").strip().lower(),
        str(agent.base_url or "").strip().rstrip("/").lower(),
        str(agent.model or "").strip().lower(),
    )


def _url_digest(url: str) -> str:
    return hashlib.sha256(url.encode("ascii", "replace")).hexdigest()


def _get_shrunk_image_cache(agent: Any) -> Optional[_ShrinkCache]:
    try:
        cache = agent._shrunk_image_cache
    except AttributeError:
        return None
    return cache if isinstance(cache, OrderedDict) else None


def has_cached_image_shrinks(agent: Any) -> bool:
    """True when ``agent`` holds at least one cached route-scoped image shrink."""
    return bool(_get_shrunk_image_cache(agent))


def record_shrunk_image_replacements(
    agent: Any,
    replacements: dict[str, str],
    *,
    active_urls: Optional[Iterable[Any]] = None,
) -> None:
    """Remember shrunk data URLs per ``(provider, base_url, model)`` so later tool-loop
    iterations and replayed turns reuse the exact same bytes without mutating canonical history.

    Pass ``active_urls`` (e.g. every inline data URL currently in ``api_messages``) so entries
    still referenced by the active conversation are never evicted while in use.
    """
    if not replacements:
        return
    cache = _get_shrunk_image_cache(agent)
    if cache is None:
        cache = agent._shrunk_image_cache = OrderedDict()
    rkey = _route_cache_key(agent)
    # In use now. Each is moved to the MRU end, so eviction from the LRU front never reaches one.
    protected: set[_ShrinkCacheKey] = set()

    def protect(key: _ShrinkCacheKey) -> None:
        cache.move_to_end(key)
        protected.add(key)

    for orig_url, shrunk_url in replacements.items():
        if not orig_url or not shrunk_url or orig_url == shrunk_url:
            continue
        # If pass 2 further shrank a pass-1 result, update the original key in place without
        # inserting a dead intermediate pass-1 key that would consume cache slots and evict live entries.
        chained = [key for key, url in cache.items() if key[0] == rkey and url == orig_url]
        for key in chained or [(rkey, _url_digest(orig_url))]:
            cache[key] = shrunk_url
            protect(key)
    active = {u for u in active_urls or () if isinstance(u, str) and u}
    digests = {_url_digest(u) for u in active}
    for key in [key for key, url in cache.items() if key[0] == rkey and (key[1] in digests or url in active)]:
        protect(key)
    while len(cache) > max(_SHRUNK_IMAGE_CACHE_MAX, len(protected)):
        cache.popitem(last=False)


def apply_cached_image_shrinks(agent: Any, api_messages: list[Any]) -> int:
    """Apply previously shrunk data URLs for the active route copy-on-write onto ``api_messages``."""
    cache = _get_shrunk_image_cache(agent)
    if not cache or not api_messages:
        return 0
    rkey = _route_cache_key(agent)
    if not any(key[0] == rkey for key in cache):
        return 0

    def _cached(part: dict[str, Any], url: str) -> Optional[dict[str, Any]]:
        entry_key = (rkey, _url_digest(url))
        shrunk = cache.get(entry_key)
        if shrunk is None or shrunk == url:
            return None
        cache.move_to_end(entry_key)
        return _replace_part_data_url(part, shrunk)

    return _rewrite_data_url_parts(api_messages, _cached)


def shrink_and_cache_image_parts(agent: Any, api_messages: list[Any], **shrink_kwargs: Any) -> bool:
    """Invoke ``agent._try_shrink_image_parts_in_messages`` and record replacements per route."""
    before_urls = snapshot_image_urls(api_messages)
    if not agent._try_shrink_image_parts_in_messages(api_messages, **shrink_kwargs):
        return False
    record_shrunk_image_replacements(
        agent,
        collect_image_url_replacements(before_urls, api_messages),
        active_urls=before_urls.values(),
    )
    return True


# ---------------------------------------------------------------------------
# Re-encoding
# ---------------------------------------------------------------------------


def _effective_target_bytes(target_bytes: Optional[int]) -> int:
    """``target_bytes`` when it is a positive int, else the default shrink target."""
    return target_bytes if isinstance(target_bytes, int) and target_bytes > 0 else _IMAGE_SHRINK_TARGET_BYTES


def _decode_pixels(data_url: str) -> Optional[tuple[int, int]]:
    """``(width, height)`` of a base64 data URL; None when Pillow is missing or the payload is corrupt."""
    try:
        _, _, data_d = data_url.partition(",")
        if not data_d or not data_url.startswith("data:"):
            return None
        from PIL import Image
        with Image.open(io.BytesIO(base64.b64decode(data_d))) as _img:
            return _img.size
    except Exception:
        return None


def _reencoded(url: str, resize_fn: Callable[..., Optional[str]], **resize_kwargs: Any) -> Optional[str]:
    """*url*'s image run through ``resize_fn``, which reads it from a file; None when it could not help."""
    header, _, data = url.partition(",")
    mime = _data_url_mime(header)
    raw = base64.b64decode(data)
    tmp = tempfile.NamedTemporaryFile(
        prefix="hermes_shrink_", suffix=_IMAGE_SUFFIX_BY_MIME.get(mime, ".jpg"), delete=False
    )
    try:
        tmp.write(raw)
        tmp.close()
        return resize_fn(Path(tmp.name), mime_type=mime, **resize_kwargs)
    finally:
        with contextlib.suppress(Exception):
            Path(tmp.name).unlink(missing_ok=True)


def _shrink_data_url(
    url: str,
    *,
    max_dimension: int,
    resize_fn: Callable[..., Optional[str]],
    target_bytes: Optional[int] = None,
    force_jpeg: bool = False,
) -> tuple[Optional[str], bool]:
    """Return ``(resized_url, unshrinkable)`` for a data URL.
    ``resized_url`` is None when no rewrite applied. ``unshrinkable`` is True only when the image violated a
    constraint and resizing failed to satisfy that same constraint, so the caller knows a retry is pointless.
    The accept gate MUST use the axis that triggered the shrink: a pixel downscale can re-encode to MORE bytes
    (PNG non-monotonic); a byte-only reject wedges."""
    effective_target = _effective_target_bytes(target_bytes)
    if not isinstance(url, str) or not url.startswith("data:"):
        return None, False
    over_bytes = len(url) > effective_target
    if not over_bytes and ((dims := _decode_pixels(url)) is None or max(dims) <= max_dimension):
        return None, False  # bytes fine, and pixels within the provider cap (tiny bytes can hold huge pixels)
    extra = {"force_jpeg": True} if force_jpeg else {}
    try:
        resized = _reencoded(url, resize_fn, max_base64_bytes=effective_target, max_dimension=max_dimension, **extra)
        if not resized:
            return None, True  # Pillow couldn't help
        new_dims = _decode_pixels(resized)
    except Exception as exc:
        logger.warning("image-shrink recovery: re-encode failed — %s", exc)
        return None, True
    # The resizer may return an over-cap blob (long side freezes at the 64px short-side floor) → still 400.
    within_cap = new_dims is None or max(new_dims) <= max_dimension
    # A dimension-triggered shrink may grow in bytes, but only when its new dimensions can be verified.
    must_lose_bytes = over_bytes or new_dims is None
    ok = within_cap and (len(resized) < len(url) or not must_lose_bytes)
    return (resized, False) if ok else (None, True)


def try_shrink_image_parts_in_messages(
    api_messages: list[Any],
    *,
    max_dimension: int = 8000,
    target_bytes: Optional[int] = None,
    force_jpeg: bool = False,
    allow_partial: bool = False,
) -> bool:
    """Re-encode oversized native image parts to recover from image-too-large or 413 errors.
    Mutates ``api_messages`` copy-on-write. Returns True if any part was replaced, False if nothing
    to shrink or Pillow could not help. Targets data-URL parts over ``target_bytes`` (default 4 MB)
    or ``max_dimension``; http(s) image URLs are left untouched.

    When ``allow_partial=True`` (whole-body HTTP 413 recovery), shrinking most bytes succeeds even
    if another image could not be decoded or shrunk further, provided total inline image bytes
    actually fell by at least 5%. Per-image caps (Anthropic 400) keep ``allow_partial=False``.
    """
    if not api_messages:
        return False
    try:
        from tools.vision_tools import _resize_image_for_vision
    except Exception as exc:
        logger.warning("image-shrink recovery: vision_tools unavailable — %s", exc)
        return False
    effective_target = _effective_target_bytes(target_bytes)
    unshrinkable_oversized = 0
    bytes_before = 0
    bytes_after = 0

    def _shrunk(part: dict[str, Any], url: str) -> Optional[dict[str, Any]]:
        nonlocal unshrinkable_oversized, bytes_before, bytes_after
        bytes_before += len(url)
        resized, unshrinkable = _shrink_data_url(
            url,
            max_dimension=max_dimension,
            resize_fn=_resize_image_for_vision,
            target_bytes=effective_target,
            force_jpeg=force_jpeg,
        )
        replacement = _replace_part_data_url(part, resized) if resized else None
        if replacement is not None and resized is not None:
            bytes_after += len(resized)
            return replacement
        bytes_after += len(url)
        if unshrinkable:
            unshrinkable_oversized += 1
        return None

    changed_count = _rewrite_data_url_parts(api_messages, _shrunk)
    target_mb = effective_target / (1024 * 1024)
    if changed_count:
        logger.info("image-shrink recovery: re-encoded %d image part(s) to fit under %.2f MB", changed_count, target_mb)
    if unshrinkable_oversized:
        if allow_partial and changed_count > 0 and bytes_before > 0 and bytes_after < bytes_before * 0.95:
            logger.info(
                "image-shrink recovery: %d image part(s) stayed unshrinkable, but total inline image "
                "payload shrank (%d -> %d bytes) — retrying",
                unshrinkable_oversized, bytes_before, bytes_after,
            )
            return True
        # An unshrinkable oversized image makes retry pointless; signal no progress even
        # if others shrank so the caller surfaces the original error.
        logger.warning(
            "image-shrink recovery: %d oversized image part(s) could not be "
            "shrunk under %.2f MB — not retrying (would re-send rejected payload)", unshrinkable_oversized,
            target_mb,
        )
        return False
    return changed_count > 0


# Re-exports, resolved on first use so importing the index stays light. In-repo callers import these names
# from their defining module: a process that outlived the update may hold a copy of this module from before
# the re-exports existed, and a name imported through it would fail there.
_REEXPORTS: dict[str, str] = {
    **dict.fromkeys((
        "DEFAULT_IMAGE_TOKEN_COST", "bind_image_token_cost", "calibrate_from_usage", "current_image_token_cost",
        "image_cost_context", "learned_image_token_cost",
    ), "agent.compaction.context_accounting"),
}


def __getattr__(name: str) -> Any:
    module = _REEXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
