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
from agent.vision_message_prep import (
    extract_media_payloads as _extract_media_payloads,
    media_placeholder as _media_placeholder,
    multimodal_envelope_tag as _multimodal_envelope_tag,
)
from session_rules.turns import _ALL_MEDIA_PART_TYPES, _IMAGE_PART_TYPES, drop_stale_api_content

logger = logging.getLogger(__name__)

_MAX_KEEP_TOOL_IMAGES = 3

# 4 MB leaves headroom under Anthropic's 5 MB; shrinking loses quality but only
# runs after a confirmed provider rejection, so the alternative is failure.
_IMAGE_SHRINK_TARGET_BYTES = 4 * 1024 * 1024
_MIN_413_IMAGE_BYTES = 256 * 1024
_MIN_413_PER_IMAGE_BYTES = 128 * 1024
_DEFAULT_413_TOTAL_IMAGE_BUDGET = 4 * 1024 * 1024
_AGGRESSIVE_413_TOTAL_IMAGE_BUDGET = 1536 * 1024
_PAYLOAD_LIMIT_MIN_BYTES = 64 * 1024
_PAYLOAD_LIMIT_MAX_BYTES = 512 * 1024 * 1024
_SHRUNK_IMAGE_CACHE_MAX = 32
_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "byte": 1,
    "bytes": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024 * 1024,
    "mib": 1024 * 1024,
    "gb": 1024 * 1024 * 1024,
    "gib": 1024 * 1024 * 1024,
}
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
    """True if ``part`` is a native media block (image, video, audio, or document)."""
    return isinstance(part, dict) and part.get("type") in _ALL_MEDIA_PART_TYPES


def _image_url_field(part: dict[str, Any]) -> Any:
    """URL carried by an OpenAI-style ``image_url`` field (``{"url": ...}`` dict or bare value)."""
    image_value = part.get("image_url")
    return image_value.get("url") if isinstance(image_value, dict) else image_value


def _content_has_images(content: Any) -> bool:
    """True if a message's ``content`` is a multimodal list with image parts."""
    return isinstance(content, list) and any(_is_image_part(p) for p in content)


def _replace_image_parts(parts: Any, placeholder: str) -> Optional[list[Any]]:
    """New parts list with every media part replaced by a text placeholder; None if none."""
    if not isinstance(parts, list) or not any(_is_image_part(p) for p in parts):
        return None
    return [({"type": "text", "text": _media_placeholder(p, placeholder)} if _is_image_part(p) else p) for p in parts]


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
    """Copy of a tool message with media payloads replaced (stale ``api_content`` dropped); ``None`` if nothing to strip."""
    content = msg.get("content")
    if isinstance(content, dict) and content.get("_multimodal"):
        tag = _multimodal_envelope_tag(content)
        summary = content.get("text_summary") or f"[{tag} removed to save context]"
        return _rewritten(msg, f"[{tag} removed] {str(summary)[:200]}")
    if (rebuilt := _rebuilt_row_parts(content)) is not None:
        # Without its marker line the saved path no longer pairs, so later turns leave the row as text.
        return _rewritten(msg, "\n".join(
            value if kind == "text" else "[screenshot removed to save context]" for kind, value in rebuilt))
    if not isinstance(content, list):
        return None
    removed_non_image = any(
        isinstance(p, dict) and p.get("type") in _ALL_MEDIA_PART_TYPES and p.get("type") not in _IMAGE_PART_TYPES
        for p in content
    )
    stripped = _replace_image_parts(content, "[screenshot removed to save context]")
    if stripped is None:
        return None
    if (
        removed_non_image
        and not any(isinstance(p, dict) and "cache_control" in p for p in stripped)
        and not any(isinstance(p, dict) and p.get("type") in _ALL_MEDIA_PART_TYPES for p in stripped)
    ):
        texts = [
            p.strip() if isinstance(p, str) else str(p.get("text") or "").strip()
            for p in stripped
            if isinstance(p, str) or (isinstance(p, dict) and p.get("type") in ("text", "input_text"))
        ]
        joined = "\n\n".join(t for t in texts if t)
        return _rewritten(msg, joined or "[media removed to save context]")
    return _rewritten(msg, stripped)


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


def _image_payload(msg: dict[str, Any], *, images_only: bool = True, exclude_remote_urls: bool = False) -> list[str]:
    """Data URL / base64 string of each image block in a message (``""`` when unmeasurable).

    Defaults to ``images_only=True`` so callers like ``vision_tools_history_budget`` never mix
    PDF/audio/video payloads into image deduplication.
    """
    return _extract_media_payloads(
        _tool_result_parts(msg.get("content")),
        images_only=images_only,
        exclude_remote_urls=exclude_remote_urls,
    )


def _collect_message_media(msg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Collect ``(inline_media_payloads, image_payloads)`` for one message in a single pass."""
    parts = _tool_result_parts(msg.get("content"))
    if not isinstance(parts, list):
        return [], []
    inline_media: list[str] = []
    images: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type not in _ALL_MEDIA_PART_TYPES:
            continue
        url_obj = (
            part.get("image_url")
            or part.get("video_url")
            or part.get("input_video")
            or part.get("video")
            or part.get("audio_url")
            or part.get("document_url")
        )
        source_obj = part.get("source")
        input_audio_obj = part.get("input_audio")
        file_obj = part.get("file")
        data = (
            (url_obj.get("url") if isinstance(url_obj, dict) else url_obj)
            or (source_obj.get("data") if isinstance(source_obj, dict) else None)
            or (input_audio_obj.get("data") if isinstance(input_audio_obj, dict) else None)
            or (file_obj.get("file_data") if isinstance(file_obj, dict) else None)
            or part.get("file_data")
            or part.get("data")
        )
        val = data if isinstance(data, str) else ""
        if not val.startswith(("http://", "https://")):
            inline_media.append(val)
        if part_type in _IMAGE_PART_TYPES:
            images.append(val)
    return inline_media, images


def evict_stale_outbound_tool_images(
    api_messages: list[dict[str, Any]], retired_ids: Optional[set[str]] = None,
) -> int:
    """Drop stale screenshot/vision payloads from the per-call API copy.

    Call this on the cloned ``api_messages`` list after sanitization — never pass persisted
    history. User uploads are reserved against the ceiling but never rewritten; non-image user
    media does not starve tool-image ``reserved_bytes``.
    """
    carriers: list[tuple[int, list[str], int]] = []  # (index, inline media payloads, image block count), newest first
    reserved_bytes = 0
    reserved_img_blocks = 0
    all_images: list[str] = []
    for i in range(len(api_messages) - 1, -1, -1):
        msg = api_messages[i]
        if not isinstance(msg, dict):
            continue
        inline_media, images = _collect_message_media(msg)
        all_images.extend(images)
        img_blocks = len(images)
        if (inline_media or img_blocks) and msg.get("role") == "tool":
            carriers.append((i, inline_media, img_blocks))
        else:
            # Exclude non-image user media (PDF/video/audio) from starving tool-image budgets.
            reserved_bytes += sum(len(s) for s in images if not s.startswith(("http://", "https://")))
            reserved_img_blocks += img_blocks
    retire = outbound_image_retire_count(
        [img_blocks for _, _, img_blocks in carriers],
        reserved_img_blocks,
        carrier_bytes_newest_first=[sum(map(len, sources)) for _, sources, _ in carriers],
        reserved_bytes=reserved_bytes,
        many_image_safe=images_all_within_many_image_limit(all_images),
    )
    retire = latched_retire_count(retire, [api_messages[i].get("tool_call_id") for i, _, _ in carriers], retired_ids)
    pruned = 0
    for i, _, _ in carriers[len(carriers) - retire:]:
        new_msg = _strip_images_from_tool_msg(api_messages[i])
        if new_msg is not None:
            api_messages[i] = new_msg
            pruned += 1
    return pruned


def _strip_images_from_content(content: Any) -> Any:
    """``content`` with image parts replaced by placeholders; unchanged (same object) when none."""
    stripped = _replace_image_parts(content, "[Attached image — stripped after compression]")
    return content if stripped is None else stripped


def _strip_historical_media(messages: list[dict[str, Any]], spared: range = range(0)) -> list[dict[str, Any]]:
    """Replace image parts in older messages with placeholder text.

    Rule 1: strip everything before the newest image-bearing user message.
    Rule 1b: the opening attachment ages out once a newer tool image exists.
    Rule 2: keep only the newest tool-result image, except tool results in a spared pending round.
    Unchanged list when nothing applies; input never mutated.
    """
    if not messages:
        return messages

    def _newest(role: str, has_images: Callable[[Any], bool]) -> int:
        hits = (i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == role)
        return max((i for i in hits if has_images(messages[i].get("content"))), default=-1)

    anchor = _newest("user", _content_has_images)
    tool_anchor = _newest("tool", _tool_content_has_images)

    if anchor <= 0 and tool_anchor < 0:
        return messages

    def _is_stale(index: int, message: dict[str, Any]) -> bool:
        if index in spared:
            return False
        return (
            (0 < anchor and index < anchor)
            or (anchor == 0 and index == 0 and tool_anchor > 0)
            or (message.get("role") == "tool" and index != tool_anchor)
        )

    def _stripped(i: int, msg: Any) -> Optional[dict[str, Any]]:
        if not isinstance(msg, dict) or not _is_stale(i, msg):
            return None
        content = msg.get("content")
        if msg.get("role") == "tool" and not isinstance(content, list):
            return _strip_images_from_tool_msg(msg) if _tool_content_has_images(content) else None
        return _rewritten(msg, _strip_images_from_content(content)) if _content_has_images(content) else None

    result = [(_stripped(i, msg), msg) for i, msg in enumerate(messages)]
    if all(new is None for new, _ in result):
        return messages
    return [msg if new is None else new for new, msg in result]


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
    return _image_part_label(part) if ptype in _IMAGE_PART_TYPES else f"[{ptype or 'attachment'}]"


# ---------------------------------------------------------------------------
# Inline data-URL access (OpenAI ``image_url`` / Anthropic base64 ``source``)
# ---------------------------------------------------------------------------


def _data_url_mime(header: str, default: str = "image/jpeg") -> str:
    """``image/*`` mime from a ``data:`` URL header, else ``default``."""
    if header.startswith("data:"):
        candidate = header[len("data:") :].split(";", 1)[0].strip()
        if candidate.startswith("image/"):
            return candidate
    return default


def _source_to_data_url(source: Any) -> Optional[str]:
    """Anthropic ``{"type": "base64", ...}`` image source → data URL, else None."""
    if not isinstance(source, dict) or source.get("type") != "base64":
        return None
    data = source.get("data")
    if not isinstance(data, str) or not data:
        return None
    media_type = str(source.get("media_type") or "image/jpeg").strip()
    return f"data:{media_type if media_type.startswith('image/') else 'image/jpeg'};base64,{data}"


def _write_data_url_to_source(source: dict[str, Any], data_url: str) -> dict[str, Any]:
    """Return a NEW source dict carrying the re-encoded payload.
    Copy-on-write: parts may be shared with the persistent history, so mutating in place would store the
    degraded image; the caller replaces the part."""
    header, _, data = data_url.partition(",")
    return {**source, "type": "base64", "media_type": _data_url_mime(header), "data": data}


def _extract_part_data_url(part: Any) -> Optional[str]:
    """Inline ``data:`` URL carried by an Anthropic or OpenAI image part, else None."""
    if not isinstance(part, dict):
        return None
    ptype = part.get("type")
    if ptype == "image":
        url = _source_to_data_url(part.get("source"))
    elif ptype in _URL_IMAGE_PART_TYPES:
        url = _image_url_field(part)
    else:
        return None
    return url if isinstance(url, str) and url.startswith("data:") else None


def _replace_part_data_url(part: dict[str, Any], new_url: str) -> Optional[dict[str, Any]]:
    """Return a copy-on-write replacement part holding ``new_url``, or None if unsupported."""
    ptype = part.get("type")
    if ptype == "image":
        source = part.get("source")
        if isinstance(source, dict):
            return {**part, "source": _write_data_url_to_source(source, new_url)}
        return None
    if ptype in _URL_IMAGE_PART_TYPES:
        image_value = part.get("image_url")
        if isinstance(image_value, dict):
            return {**part, "image_url": {**image_value, "url": new_url}}
        if isinstance(image_value, str):
            return {**part, "image_url": new_url}
    return None


def _iter_data_url_parts(api_messages: Optional[list[Any]]) -> Iterator[tuple[int, int, str]]:
    """Yield ``(msg_idx, part_idx, url)`` for every inline ``data:`` image part."""
    for msg_idx, msg in enumerate(api_messages or ()):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            url = _extract_part_data_url(part)
            if url is not None:
                yield msg_idx, part_idx, url


def _rewrite_data_url_parts(api_messages: list[Any], rewrite: _PartRewrite) -> int:
    """Apply ``rewrite(part, url)`` to every inline ``data:`` image part, copy-on-write.

    Part/source dicts can alias stored history, so a replaced part lands in a NEW content list
    reassigned onto the per-call message. Returns how many parts were replaced.
    """
    replaced = 0
    for msg in api_messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        new_content: Optional[list[Any]] = None
        for part_idx, part in enumerate(content):
            url = _extract_part_data_url(part)
            if url is None:
                continue
            replacement = rewrite(part, url)
            if replacement is None:
                continue
            if new_content is None:
                new_content = list(content)
            new_content[part_idx] = replacement
            replaced += 1
        if new_content is not None:
            msg["content"] = new_content
    return replaced


# ---------------------------------------------------------------------------
# HTTP 413 budget
# ---------------------------------------------------------------------------


def parse_payload_limit_bytes(error_msg: str) -> Optional[int]:
    """Parse a provider-declared HTTP body byte cap from a 413 error string, or None.

    When a message states both the sent size and the cap (e.g. ``"18.5 MB exceeds 10 MB"``),
    the smaller valid size is the cap because 413 fires only when ``sent > cap``.
    """
    if not isinstance(error_msg, str) or not error_msg:
        return None
    candidates: list[int] = []
    for raw_num, raw_unit in _BYTE_SIZE_RE.findall(error_msg):
        mult = _BYTE_UNIT_MULTIPLIERS.get(raw_unit.lower())
        if not mult:
            continue
        size = int(float(raw_num) * mult)
        if _PAYLOAD_LIMIT_MIN_BYTES <= size <= _PAYLOAD_LIMIT_MAX_BYTES:
            candidates.append(size)
    return min(candidates) if candidates else None


def _water_fill_per_image_budget(
    lengths: list[int],
    total_budget: int,
    *,
    min_per_image: int = _MIN_413_PER_IMAGE_BYTES,
) -> Optional[int]:
    """Per-image ceiling that fits ``lengths`` within ``total_budget`` without taxing small parts."""
    remaining = total_budget
    pending = sorted(lengths)
    for idx, size in enumerate(pending):
        share = remaining // (len(pending) - idx)
        if size <= share:
            remaining -= size
        else:
            target = max(min_per_image, min(_IMAGE_SHRINK_TARGET_BYTES, share))
            return target if max(pending) > target else None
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
    limit_bytes = parse_payload_limit_bytes(error_msg)
    # Even a small image can push a turn over a declared body cap; only apply the small-image
    # shortcuts when removing images wouldn't bring the serialized body back below the limit.
    crosses_cap = limit_bytes is not None and total_serialized_bytes - total_img < limit_bytes <= total_serialized_bytes
    if not crosses_cap and (
        total_img < _MIN_413_IMAGE_BYTES
        or (total_img < 1024 * 1024 and total_img < total_serialized_bytes * 0.15)
    ):
        return None
    min_per_image = _MIN_413_PER_IMAGE_BYTES
    if limit_bytes is not None:
        non_image = max(0, total_serialized_bytes - total_img)
        # Reserve 30% of the declared body limit for system prompt, tool schemas and JSON framing.
        safe_body = int(limit_bytes * 0.70)
        # Only skip shrinking when non-image bytes alone already reach the declared cap (not merely
        # the 70% heuristic margin) while images fit comfortably on their own: when safe_body <=
        # non_image < limit_bytes, shrinking the image can still fit the request under limit_bytes.
        if non_image >= limit_bytes and total_img < safe_body:
            return None
        if not aggressive:
            headroom = safe_body - non_image if non_image < safe_body else int((limit_bytes - non_image) * 0.85)
            if crosses_cap and headroom > 0:
                min_per_image = min(_MIN_413_PER_IMAGE_BYTES, max(16 * 1024, headroom // len(lengths)))
            budget_from_cap = max(min_per_image * len(lengths), headroom)
            total_budget = min(budget_from_cap, int(total_img * 0.65))
        else:
            if crosses_cap and limit_bytes > non_image:
                min_per_image = min(_MIN_413_PER_IMAGE_BYTES, max(16 * 1024, int((limit_bytes - non_image) * 0.60) // len(lengths)))
            total_budget = min(_AGGRESSIVE_413_TOTAL_IMAGE_BUDGET, int(total_img * 0.40))
    elif aggressive:
        total_budget = min(_AGGRESSIVE_413_TOTAL_IMAGE_BUDGET, int(total_img * 0.40))
    else:
        total_budget = min(_DEFAULT_413_TOTAL_IMAGE_BUDGET, int(total_img * 0.45))
    return _water_fill_per_image_budget(lengths, total_budget, min_per_image=min_per_image)


# ---------------------------------------------------------------------------
# Route-scoped shrink cache
# ---------------------------------------------------------------------------


def snapshot_image_urls(api_messages: list[Any]) -> dict[tuple[int, int], str]:
    """Capture ``{(msg_idx, part_idx): data_url}`` before a shrink pass."""
    return {(m_idx, p_idx): url for m_idx, p_idx, url in _iter_data_url_parts(api_messages)}


def collect_image_url_replacements(before: dict[tuple[int, int], str], api_messages: list[Any]) -> dict[str, str]:
    """Map ``original_url -> new_url`` for every inline image part replaced since ``before``."""
    if not before:
        return {}
    replacements: dict[str, str] = {}
    for m_idx, p_idx, new_url in _iter_data_url_parts(api_messages):
        orig_url = before.get((m_idx, p_idx))
        if orig_url and orig_url != new_url:
            replacements[orig_url] = new_url
    return replacements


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
        cache = OrderedDict()
        agent._shrunk_image_cache = cache
    rkey = _route_cache_key(agent)
    protected: set[_ShrinkCacheKey] = set()
    for orig_url, shrunk_url in replacements.items():
        if not orig_url or not shrunk_url or orig_url == shrunk_url:
            continue
        # If pass 2 further shrank a pass-1 result, update the original key in place without
        # inserting a dead intermediate pass-1 key that would consume cache slots and evict live entries.
        chained = False
        for existing_key, existing_val in list(cache.items()):
            if existing_key[0] == rkey and existing_val == orig_url:
                cache[existing_key] = shrunk_url
                cache.move_to_end(existing_key)
                protected.add(existing_key)
                chained = True
        if not chained:
            entry_key = (rkey, _url_digest(orig_url))
            cache[entry_key] = shrunk_url
            cache.move_to_end(entry_key)
            protected.add(entry_key)
    if active_urls:
        active_set = {u for u in active_urls if isinstance(u, str) and u}
        active_digests = {_url_digest(u) for u in active_set}
        for existing_key, existing_val in list(cache.items()):
            if existing_key[0] == rkey and (existing_key[1] in active_digests or existing_val in active_set):
                cache.move_to_end(existing_key)
                protected.add(existing_key)
    # Every protected entry was moved to the MRU end above, so popping from the LRU front
    # never evicts an entry in ``protected`` while keeping size bounded at ``max_entries``.
    max_entries = max(_SHRUNK_IMAGE_CACHE_MAX, len(protected))
    while len(cache) > max_entries:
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
    triggered_by = "bytes" if len(url) > effective_target else None  # over byte budget
    if triggered_by is None:
        # Bytes fine; check pixels against the provider cap (tiny bytes, huge pixels).
        dims = _decode_pixels(url)
        if dims is None or max(dims) <= max_dimension:
            return None, False
        triggered_by = "dimension"
    try:
        header, _, data = url.partition(",")
        mime = _data_url_mime(header)
        raw = base64.b64decode(data)
        tmp = tempfile.NamedTemporaryFile(
            prefix="hermes_shrink_", suffix=_IMAGE_SUFFIX_BY_MIME.get(mime, ".jpg"), delete=False
        )
        try:
            tmp.write(raw)
            tmp.close()
            resize_kwargs: dict[str, Any] = {
                "mime_type": mime,
                "max_base64_bytes": effective_target,
                "max_dimension": max_dimension,
            }
            if force_jpeg:
                resize_kwargs["force_jpeg"] = True
            resized = resize_fn(Path(tmp.name), **resize_kwargs)
        finally:
            with contextlib.suppress(Exception):
                Path(tmp.name).unlink(missing_ok=True)
        if not resized:
            return None, True  # Pillow couldn't help
        new_dims = _decode_pixels(resized)
        if triggered_by == "bytes":
            # Byte budget is binding — bytes must shrink; and the resizer may return an
            # over-cap blob (long side freezes at the 64px short-side floor) → still 400.
            ok = len(resized) < len(url) and (new_dims is None or max(new_dims) <= max_dimension)
        elif new_dims is not None:
            # Dimension cap is binding: accept a byte-larger re-encode if now within cap.
            ok = max(new_dims) <= max_dimension
        else:
            # Can't verify dimensions: fall back to the bytes-must-shrink gate so we never
            # accept an unverifiable byte-larger blob.
            ok = len(resized) < len(url)
        return (resized, False) if ok else (None, True)
    except Exception as exc:
        logger.warning("image-shrink recovery: re-encode failed — %s", exc)
        return None, triggered_by is not None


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
    "DEFAULT_IMAGE_TOKEN_COST": "agent.compaction.context_accounting",
    "bind_image_token_cost": "agent.compaction.context_accounting",
    "calibrate_from_usage": "agent.compaction.context_accounting",
    "current_image_token_cost": "agent.compaction.context_accounting",
    "image_cost_context": "agent.compaction.context_accounting",
    "learned_image_token_cost": "agent.compaction.context_accounting",
}


def __getattr__(name: str) -> Any:
    module = _REEXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
