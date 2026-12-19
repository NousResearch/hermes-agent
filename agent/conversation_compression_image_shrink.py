"""Re-encode oversized inline image parts after a provider rejects a request as image-too-large.

Sibling of ``agent/conversation_compression.py``; reached through the agent's
``_try_shrink_image_parts_in_messages`` and the error classifier's size check.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import hashlib
import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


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
_BYTE_UNIT_MULTIPLIERS = {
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
_IMAGE_SUFFIX_BY_MIME = {
    "image/png": ".png", "image/gif": ".gif", "image/webp": ".webp", "image/jpeg": ".jpg", "image/jpg": ".jpg",
    "image/bmp": ".bmp",
}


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


def _extract_part_data_url(part: Any) -> Optional[str]:
    """Inline ``data:`` URL carried by an Anthropic or OpenAI image part, else None."""
    if not isinstance(part, dict):
        return None
    ptype = part.get("type")
    if ptype == "image":
        url = _source_to_data_url(part.get("source"))
    elif ptype in {"image_url", "input_image"}:
        image_value = part.get("image_url")
        url = image_value.get("url") if isinstance(image_value, dict) else image_value
    else:
        return None
    return url if isinstance(url, str) and url.startswith("data:") else None


def _replace_part_data_url(part: dict, new_url: str) -> Optional[dict]:
    """Return a copy-on-write replacement part holding ``new_url``, or None if unsupported."""
    ptype = part.get("type")
    if ptype == "image":
        source = part.get("source")
        if isinstance(source, dict):
            return {**part, "source": _write_data_url_to_source(source, new_url)}
        return None
    if ptype in {"image_url", "input_image"}:
        image_value = part.get("image_url")
        if isinstance(image_value, dict):
            return {**part, "image_url": {**image_value, "url": new_url}}
        if isinstance(image_value, str):
            return {**part, "image_url": new_url}
    return None


def _iter_data_url_parts(api_messages: list):
    """Yield ``(msg_idx, part_idx, part, url)`` for every inline ``data:`` image part."""
    for msg_idx, msg in enumerate(api_messages or ()):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            url = _extract_part_data_url(part)
            if url is not None:
                yield msg_idx, part_idx, part, url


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
    api_messages: list,
    *,
    total_serialized_bytes: int,
    error_msg: str = "",
    aggressive: bool = False,
) -> Optional[int]:
    """Compute a per-image byte budget for HTTP 413 shrink recovery, or None when images
    are not a meaningful contributor to the oversized request."""
    lengths = [len(url) for _, _, _, url in _iter_data_url_parts(api_messages)]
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


def _image_ordinal_urls(api_messages: list):
    """Yield ``((msg_idx, image_ordinal), url)``; ordinals ignore the scale-note text parts a shrink inserts."""
    ordinal: dict[int, int] = {}
    for m_idx, _, _, url in _iter_data_url_parts(api_messages):
        n = ordinal.get(m_idx, 0)
        ordinal[m_idx] = n + 1
        yield (m_idx, n), url


def snapshot_image_urls(api_messages: list) -> dict[tuple[int, int], str]:
    """Capture ``{(msg_idx, image_ordinal): data_url}`` before a shrink pass."""
    return dict(_image_ordinal_urls(api_messages))


def collect_image_url_replacements(before: dict[tuple[int, int], str], api_messages: list) -> dict[str, str]:
    """Map ``original_url -> new_url`` for every inline image part replaced since ``before``."""
    if not before:
        return {}
    replacements: dict[str, str] = {}
    for key, new_url in _image_ordinal_urls(api_messages):
        orig_url = before.get(key)
        if orig_url and orig_url != new_url:
            replacements[orig_url] = new_url
    return replacements


def _route_cache_key(agent: Any) -> tuple[str, str, str]:
    return (
        str(agent.provider or "").strip().lower(),
        str(agent.base_url or "").strip().rstrip("/").lower(),
        str(agent.model or "").strip().lower(),
    )


def _url_digest(url: str) -> str:
    return hashlib.sha256(url.encode("ascii", "replace")).hexdigest()


def _get_shrunk_image_cache(agent: Any) -> Optional[OrderedDict]:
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
    active_urls: Optional[Any] = None,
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
    protected: set[tuple[tuple[str, str, str], str]] = set()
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
    _prune_dims_memo(agent)


class _ScaleNotePart(dict):
    """A plain ``{"type", "text"}`` part on the wire; the subclass marks the notes this module owns, so
    user text is never read as metadata or mutated. ``orig_dims`` is the pre-shrink pixel size;
    ``owned_scale_note`` lets image strippers drop the note without importing this module."""

    owned_scale_note = True

    def __init__(self, text_type: str, text: str, orig_dims: tuple):
        super().__init__(type=text_type, text=text)
        self.orig_dims = tuple(orig_dims)


def _scale_note(orig_dims: Optional[tuple], new_dims: Optional[tuple]) -> Optional[str]:
    """``vision_analyze``'s downscale disclosure, or None when pixel size is unknown or unchanged."""
    if not orig_dims or not new_dims or tuple(orig_dims) == tuple(new_dims):
        return None
    try:
        from tools.vision_tools import _build_scale_note
    except ImportError:
        return None
    (ow, oh), (nw, nh) = orig_dims, new_dims
    return _build_scale_note({"orig_width": ow, "orig_height": oh, "new_width": nw, "new_height": nh}, None)


def is_scale_note(part: Any) -> bool:
    """True for a scale note this module owns; image strippers drop it with its image."""
    return isinstance(part, _ScaleNotePart)


def copy_part_without(part: dict, key: str) -> dict:
    """Copy of ``part`` minus ``key`` that keeps a scale note's ownership and original size."""
    if isinstance(part, _ScaleNotePart):
        note = _ScaleNotePart(part.get("type", "text"), part.get("text", ""), part.orig_dims)
        note.update({k: v for k, v in part.items() if k not in {key, "type", "text"}})
        return note
    return {k: v for k, v in part.items() if k != key}


def _cached_dims(agent: Any, entry_key: tuple, orig_url: str, shrunk_url: str) -> tuple:
    """``(orig_dims, new_dims)`` for a cache entry, decoded once per agent/route entry and shrunk value."""
    memo = getattr(agent, "_shrunk_image_dims", None)
    if not isinstance(memo, OrderedDict):
        memo = agent._shrunk_image_dims = OrderedDict()
    hit = memo.get(entry_key)
    if hit is not None and hit[0] is shrunk_url:
        memo.move_to_end(entry_key)
        return hit[1], hit[2]
    dims = (_decode_pixels(orig_url), _decode_pixels(shrunk_url))
    memo[entry_key] = (shrunk_url, *dims)
    _prune_dims_memo(agent)
    return dims


def _prune_dims_memo(agent: Any) -> None:
    """Keep the dims memo a subset of the live shrink cache (its own bound, incl. protected entries),
    so it never retains a payload the cache evicted or re-chained."""
    memo = getattr(agent, "_shrunk_image_dims", None)
    if not isinstance(memo, OrderedDict):
        return
    cache = _get_shrunk_image_cache(agent) or {}
    for key in [k for k, hit in memo.items() if cache.get(k) is not hit[0]]:
        del memo[key]


def _owned_note_after(content: list, image_idx: int) -> Optional[_ScaleNotePart]:
    nxt = content[image_idx + 1] if image_idx + 1 < len(content) else None
    return nxt if isinstance(nxt, _ScaleNotePart) else None


def _original_dims(content: list, image_idx: int, url: str) -> Optional[tuple]:
    """Pre-shrink pixel size: from an earlier pass's owned note (the url is already shrunk), else decoded."""
    prior = _owned_note_after(content, image_idx)
    return prior.orig_dims if prior is not None else _decode_pixels(url)


def _place_scale_notes(content: list, notes: list) -> None:
    """Put an owned note right after each re-encoded image, replacing this module's previous note
    (``None`` drops it). ``notes`` holds ``(image_idx, orig_dims, new_dims)``; ``content`` is a fresh list."""
    for image_idx, orig_dims, new_dims in sorted(notes, key=lambda item: item[0], reverse=True):
        text = _scale_note(orig_dims, new_dims)
        stale = _owned_note_after(content, image_idx) is not None
        if not text:
            if stale:
                del content[image_idx + 1]
            continue
        image_part = content[image_idx]
        text_type = "input_text" if isinstance(image_part, dict) and image_part.get("type") == "input_image" else "text"
        note_part = _ScaleNotePart(text_type, text, orig_dims)
        if stale:
            content[image_idx + 1] = note_part
        else:
            content.insert(image_idx + 1, note_part)


def apply_cached_image_shrinks(agent: Any, api_messages: list) -> int:
    """Apply previously shrunk data URLs for the active route copy-on-write onto ``api_messages``."""
    cache = _get_shrunk_image_cache(agent)
    if not cache or not api_messages:
        return 0
    rkey = _route_cache_key(agent)
    if not any(key[0] == rkey for key in cache):
        return 0
    replaced = 0
    for msg in api_messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        new_content: list | None = None
        notes: list = []
        for part_idx, part in enumerate(content):
            url = _extract_part_data_url(part)
            if url is None:
                continue
            entry_key = (rkey, _url_digest(url))
            shrunk = cache.get(entry_key)
            if shrunk is None or shrunk == url:
                continue
            if isinstance(cache, OrderedDict):
                cache.move_to_end(entry_key)
            replacement = _replace_part_data_url(part, shrunk)
            if replacement is not None:
                if new_content is None:
                    new_content = list(content)
                new_content[part_idx] = replacement
                replaced += 1
                notes.append((part_idx, *_cached_dims(agent, entry_key, url, shrunk)))
        if new_content is not None:
            _place_scale_notes(new_content, notes)
            msg["content"] = new_content
    return replaced


def shrink_and_cache_image_parts(agent: Any, api_messages: list, **shrink_kwargs: Any) -> bool:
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


def _data_url_mime(header: str, default: str = "image/jpeg") -> str:
    """``image/*`` mime from a ``data:`` URL header, else ``default``."""
    if header.startswith("data:"):
        candidate = header[len("data:") :].split(";", 1)[0].strip()
        if candidate.startswith("image/"):
            return candidate
    return default


def _decode_pixels(data_url: str) -> Optional[tuple]:
    """``(width, height)`` of a base64 data URL; None when Pillow is missing or the payload is corrupt."""
    try:
        import base64, io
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
    resize_fn: Any,
    target_bytes: Optional[int] = None,
    force_jpeg: bool = False,
) -> tuple:
    """Return ``(resized_url, unshrinkable)`` for a data URL.
    ``resized_url`` is None when no rewrite applied. ``unshrinkable`` is True only when the image violated a
    constraint and resizing failed to satisfy that same constraint, so the caller knows a retry is pointless.
    The accept gate MUST use the axis that triggered the shrink: a pixel downscale can re-encode to MORE bytes
    (PNG non-monotonic); a byte-only reject wedges."""
    effective_target = (
        target_bytes if isinstance(target_bytes, int) and target_bytes > 0 else _IMAGE_SHRINK_TARGET_BYTES
    )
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
        import base64 as _b64
        raw = _b64.b64decode(data)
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


def _source_to_data_url(source: Any) -> Optional[str]:
    """Anthropic ``{"type": "base64", ...}`` image source → data URL, else None."""
    if not isinstance(source, dict) or source.get("type") != "base64":
        return None
    data = source.get("data")
    if not isinstance(data, str) or not data:
        return None
    media_type = str(source.get("media_type") or "image/jpeg").strip()
    return f"data:{media_type if media_type.startswith('image/') else 'image/jpeg'};base64,{data}"


def _write_data_url_to_source(source: dict, data_url: str) -> dict:
    """Return a NEW source dict carrying the re-encoded payload.
    Copy-on-write: parts may be shared with the persistent history, so mutating in place would store the
    degraded image; the caller replaces the part."""
    header, _, data = data_url.partition(",")
    return {**source, "type": "base64", "media_type": _data_url_mime(header), "data": data}


def try_shrink_image_parts_in_messages(
    api_messages: list,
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
    effective_target = (
        target_bytes if isinstance(target_bytes, int) and target_bytes > 0 else _IMAGE_SHRINK_TARGET_BYTES
    )
    changed_count = 0
    unshrinkable_oversized = 0
    bytes_before = 0
    bytes_after = 0
    # Scale notes are placed only once the pass is accepted, so a rejected shrink adds no disclosure.
    pending_notes: list[tuple[list, list]] = []

    def _shrink(url: Any) -> tuple:
        return _shrink_data_url(
            url,
            max_dimension=max_dimension,
            resize_fn=_resize_image_for_vision,
            target_bytes=effective_target,
            force_jpeg=force_jpeg,
        )

    for msg in api_messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        # Copy-on-write: part/source dicts can alias stored history, so build a new
        # content list and reassign msg["content"] on the per-call copy.
        new_content: list | None = None
        notes: list = []
        for part_idx, part in enumerate(content):
            url = _extract_part_data_url(part)
            if url is None:
                continue
            bytes_before += len(url)
            resized, unshrinkable = _shrink(url)
            replacement = _replace_part_data_url(part, resized) if resized else None
            if replacement is not None and resized is not None:
                if new_content is None:
                    new_content = list(content)
                new_content[part_idx] = replacement
                changed_count += 1
                bytes_after += len(resized)
                notes.append((part_idx, _original_dims(content, part_idx, url), _decode_pixels(resized)))
            else:
                bytes_after += len(url)
                if unshrinkable:
                    unshrinkable_oversized += 1
        if new_content is not None:
            msg["content"] = new_content
            if notes:
                pending_notes.append((new_content, notes))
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
            for fresh_content, notes in pending_notes:
                _place_scale_notes(fresh_content, notes)
            return True
        # An unshrinkable oversized image makes retry pointless; signal no progress even
        # if others shrank so the caller surfaces the original error.
        logger.warning(
            "image-shrink recovery: %d oversized image part(s) could not be "
            "shrunk under %.2f MB — not retrying (would re-send rejected payload)", unshrinkable_oversized,
            target_mb,
        )
        return False
    for fresh_content, notes in pending_notes:
        _place_scale_notes(fresh_content, notes)
    return changed_count > 0
