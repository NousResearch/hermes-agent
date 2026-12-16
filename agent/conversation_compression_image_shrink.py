"""Re-encode inline image parts after a provider rejects a request for its size.

Two recoveries share the re-encode: ``try_shrink_image_parts_in_messages`` (one image over a
per-image cap, ``image_too_large``) and ``fit_turn_uploads`` (the whole request over the
provider's byte limit, an HTTP 413, decided by ``agent.turn.decide.request_bytes``). Sibling of
``agent/conversation_compression.py``; reached through the agent's
``_try_shrink_image_parts_in_messages``, the 413 recovery and the error classifier's size check.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from agent.turn.decide.request_bytes import Fit, parse_byte_limit, plan_fit, quoted_limit, settle_fit

logger = logging.getLogger(__name__)


# 4 MB leaves headroom under Anthropic's 5 MB; shrinking loses quality but only
# runs after a confirmed provider rejection, so the alternative is failure.
_IMAGE_SHRINK_TARGET_BYTES = 4 * 1024 * 1024
_IMAGE_SUFFIX_BY_MIME = {
    "image/png": ".png", "image/gif": ".gif", "image/webp": ".webp", "image/jpeg": ".jpg", "image/jpg": ".jpg",
    "image/bmp": ".bmp",
}
# Each re-encode works on its own temp file and its own Pillow image, so uploads fit in parallel.
_FIT_WORKERS = 4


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
        import io
        _, _, data_d = data_url.partition(",")
        if not data_d or not data_url.startswith("data:"):
            return None
        from PIL import Image
        with Image.open(io.BytesIO(base64.b64decode(data_d))) as _img:
            return _img.size
    except Exception:
        return None


def _reencode_data_url(url: str, resize_fn: Any, **resize_kwargs: Any) -> Optional[str]:
    """``resize_fn``'s rewrite of a data URL, through a temp file it can open."""
    header, _, data = url.partition(",")
    mime = _data_url_mime(header)
    tmp = tempfile.NamedTemporaryFile(
        prefix="hermes_shrink_", suffix=_IMAGE_SUFFIX_BY_MIME.get(mime, ".jpg"), delete=False
    )
    try:
        tmp.write(base64.b64decode(data))
        tmp.close()
        return resize_fn(Path(tmp.name), mime_type=mime, **resize_kwargs)
    finally:
        with contextlib.suppress(Exception):
            Path(tmp.name).unlink(missing_ok=True)


def _shrink_data_url(url: str, *, max_dimension: int, resize_fn: Any) -> tuple:
    """Return ``(resized_url, unshrinkable)`` for a data URL.
    ``resized_url`` is None when no rewrite applied. ``unshrinkable`` is True only when the image violated a
    constraint and resizing failed to satisfy that same constraint, so the caller knows a retry is pointless.
    The accept gate MUST use the axis that triggered the shrink: a pixel downscale can re-encode to MORE bytes
    (PNG non-monotonic); a byte-only reject wedges."""
    target_bytes = _IMAGE_SHRINK_TARGET_BYTES
    if not isinstance(url, str) or not url.startswith("data:"):
        return None, False
    triggered_by = "bytes" if len(url) > target_bytes else None  # over byte budget
    if triggered_by is None:
        # Bytes fine; check pixels against the provider cap (tiny bytes, huge pixels).
        dims = _decode_pixels(url)
        if dims is None or max(dims) <= max_dimension:
            return None, False
        triggered_by = "dimension"
    try:
        resized = _reencode_data_url(url, resize_fn, max_base64_bytes=target_bytes, max_dimension=max_dimension)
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


def _part_image_url(part: Any) -> Optional[str]:
    """The image URL of a content part in any of the three wire shapes, else None."""
    if not isinstance(part, dict):
        return None
    if part.get("type") == "image":
        return _source_to_data_url(part.get("source")) or ""
    if part.get("type") in {"image_url", "input_image"}:
        # OpenAI chat.completions: {"image_url": {"url": "data:..."}}; Responses: {"image_url": "data:..."}
        value = part.get("image_url")
        url = value.get("url", "") if isinstance(value, dict) else value
        return url if isinstance(url, str) else None
    return None


def _part_with_image_url(part: dict, url: str) -> dict:
    """Copy of ``part`` carrying ``url`` (copy-on-write, see ``_write_data_url_to_source``)."""
    if part.get("type") == "image":
        return {**part, "source": _write_data_url_to_source(part["source"], url)}
    value = part.get("image_url")
    return {**part, "image_url": {**value, "url": url} if isinstance(value, dict) else url}


def _replace_parts(msg: dict, replacements: dict[int, str]) -> None:
    """Rebind ``msg["content"]`` to a new list with the parts at the given indexes rewritten.
    Parts can alias stored history, so the list is rebuilt on the per-call copy, never mutated."""
    content = list(msg["content"])
    for idx, url in replacements.items():
        content[idx] = _part_with_image_url(content[idx], url)
    msg["content"] = content


def try_shrink_image_parts_in_messages(api_messages: list, *, max_dimension: int = 8000) -> bool:
    """Re-encode oversized native image parts to recover from image-too-large errors.
    Mutates ``api_messages`` in place. Returns True if any part was replaced, False if nothing to shrink or
    Pillow could not help. Targets data-URL parts over 4 MB or ``max_dimension`` (Anthropic's per-side pixel
    cap, parsed from the rejection by the caller); http(s) image URLs are left untouched."""
    if not api_messages:
        return False
    try:
        from tools.vision_tools import _resize_image_for_vision
    except Exception as exc:
        logger.warning("image-shrink recovery: vision_tools unavailable — %s", exc)
        return False
    changed_count = 0
    # Track over-target parts that could not be shrunk: if any remain, a retry
    # re-sends the same payload and wastes the single retry budget.
    unshrinkable_oversized = 0
    for msg in api_messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        replacements: dict[int, str] = {}
        for part_idx, part in enumerate(content):
            url = _part_image_url(part)
            if url is None:
                continue
            resized, unshrinkable = _shrink_data_url(url, max_dimension=max_dimension, resize_fn=_resize_image_for_vision)
            if resized:
                replacements[part_idx] = resized
            elif unshrinkable:
                unshrinkable_oversized += 1
        if replacements:
            _replace_parts(msg, replacements)
            changed_count += len(replacements)
    target_mb = _IMAGE_SHRINK_TARGET_BYTES / (1024 * 1024)
    if changed_count:
        logger.info("image-shrink recovery: re-encoded %d image part(s) to fit under %.0f MB", changed_count, target_mb)
    if unshrinkable_oversized:
        # An unshrinkable oversized image makes retry pointless; signal no progress even
        # if others shrank so the caller surfaces the original error.
        logger.warning(
            "image-shrink recovery: %d oversized image part(s) could not be "
            "shrunk under %.0f MB — not retrying (would re-send rejected payload)", unshrinkable_oversized,
            target_mb,
        )
        return False
    return changed_count > 0


# ── Whole-request byte fit (HTTP 413) ──────────────────────────────────────


@dataclass(frozen=True)
class UploadFit:
    """Outcome of ``fit_turn_uploads``: the verdict, how many uploads were re-encoded, the
    request size before and after (bytes), and the limit the rejection quoted, if any."""

    verdict: Fit
    count: int
    before: int
    after: int
    limit: Optional[int]


_MAX_FITTED_RENDITIONS = 32


@dataclass(frozen=True)
class _Rendition:
    url: str
    digest: str
    orig_len: int


def _url_digest(url: str) -> str:
    """Stable SHA-256 hex key for a data URL so the latch never pins multi-MB original strings."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def fitted_renditions(agent: Any) -> dict[str, str]:
    """The agent's content-addressed latch of SHA-256(original image URL) → fitted rendition.
    ``agent._fitted_image_renditions`` holds ``orig_digest → _Rendition``; the keys hash image bytes,
    never session-local IDs, so the store survives compaction's ``session_id`` rotation and a
    ``TEXT_BOUND`` fit→compact→resend never replays full-size originals."""
    return {k: r.url for k, r in agent._fitted_image_renditions.items()}


def _prune_inactive_renditions(store: dict[str, _Rendition], active_digests: set[str]) -> None:
    """Evict oldest renditions no longer referenced in ``api_messages`` once over the cap.
    Live history entries (matched by either original or fitted digest) are never evicted."""
    if len(store) <= _MAX_FITTED_RENDITIONS:
        return
    for key in list(store):
        if len(store) <= _MAX_FITTED_RENDITIONS:
            break
        rec = store[key]
        if key in active_digests or rec.digest in active_digests:
            continue
        store.pop(key, None)


def _latch_rendition(agent: Any, orig_url: str, new_url: str) -> None:
    store: dict[str, _Rendition] = agent._fitted_image_renditions
    store[_url_digest(orig_url)] = _Rendition(url=new_url, digest=_url_digest(new_url), orig_len=len(orig_url))


def _iter_image_urls(messages: list) -> Iterator[tuple[dict, int, str]]:
    """Yield ``(message, part_index, url)`` for every readable image part in ``messages``."""
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for i, part in enumerate(content):
            url = _part_image_url(part)
            if url:
                yield msg, i, url


def apply_fitted_renditions(
    agent: Any, api_messages: list, *, retained_messages: Optional[list] = None,
) -> int:
    """Swap latched renditions into the per-call ``api_messages``; returns parts swapped.
    Runs before the send-path image eviction, so eviction counts the fitted bytes.
    A rendition stays while its original or fitted image appears in the request or in
    ``retained_messages`` (pre-selection history), so a request-only ``select_context()``
    omission never drops a smaller copy before its image returns."""
    store: dict[str, _Rendition] = agent._fitted_image_renditions
    if not store:
        if agent._rendition_digest_memo:
            agent._rendition_digest_memo = {}
        return 0
    orig_lengths = {r.orig_len for r in store.values()}
    prev_memo: dict[int, tuple[str, str]] = agent._rendition_digest_memo
    next_memo: dict[int, tuple[str, str]] = {}

    def _digest_cached(u: str) -> str:
        hit = next_memo.get(id(u)) or prev_memo.get(id(u))
        d = hit[1] if hit is not None and hit[0] is u else _url_digest(u)
        next_memo[id(u)] = (u, d)
        return d

    pending: dict[int, tuple[dict, dict[int, str]]] = {}
    for msg, i, url in _iter_image_urls(api_messages):
        if len(url) in orig_lengths and (rec := store.get(_digest_cached(url))) is not None:
            pending.setdefault(id(msg), (msg, {}))[1][i] = rec.url
    for msg, replacements in pending.values():
        _replace_parts(msg, replacements)

    # Prune against the union of the request and retained history: /new, /resume and compaction
    # free unreferenced renditions at once, while /branch and select_context() omissions keep them.
    over_cap = len(store) > _MAX_FITTED_RENDITIONS
    seen_lengths: set[int] = set()
    active_digests: set[str] = set()
    for source in (api_messages, retained_messages or []):
        for _msg, _i, url in _iter_image_urls(source):
            seen_lengths.add(len(url))
            if over_cap:
                active_digests.add(_digest_cached(url))
    for key in [k for k, r in store.items() if r.orig_len not in seen_lengths and len(r.url) not in seen_lengths]:
        store.pop(key, None)
    if over_cap:
        _prune_inactive_renditions(store, active_digests)
    agent._rendition_digest_memo = next_memo if store else {}
    return sum(len(r) for _, r in pending.values())


def _turn_upload_message_index(messages: list) -> Optional[int]:
    """Index of the current unaccepted user turn message, or ``None`` once an assistant message
    follows it (on tool-loop iterations the provider already accepted those uploads)."""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            return None
        if role == "user":
            return idx
    return None


def _strip_inline_data_images(parts: list, *, model: str = "") -> tuple[list, int]:
    kept = [p for p in parts if not ((u := _part_image_url(p)) and u.startswith("data:"))]
    dropped = len(parts) - len(kept)
    if dropped:
        target = f" for {model}" if model else ""
        kept.append({"type": "text", "text": f"[{dropped} image(s) not sent: exceeded request size limit{target}]"})
    return kept, dropped


def strip_turn_uploads(messages: list, *, model: str = "", agent: Any = None) -> int:
    """Replace rejected inline image uploads on this turn's unaccepted user message with a text stub.

    Called only on ``Fit.TURN_TOO_LARGE`` (the provider never accepted the uploads), so a
    follow-up turn in the same session does not replay the rejected batch and trigger wasted
    text compaction. Pops ``_DB_PERSISTED_MARKER``, drops replay sidecars via
    ``drop_stale_api_content``, and strips any list-valued ``agent._persist_user_message_override``
    so TUI/desktop persistence cannot write the rejected images back into the session DB.
    Returns the number of image parts removed from ``content``.
    """
    from agent.context_compressor import _DB_PERSISTED_MARKER
    from session_rules.turns import drop_stale_api_content

    msg_idx = _turn_upload_message_index(messages)
    if msg_idx is None:
        return 0
    msg = messages[msg_idx]
    parts = msg.get("content")
    if not isinstance(parts, list):
        return 0
    kept, dropped = _strip_inline_data_images(parts, model=model)
    if dropped:
        msg["content"] = kept
        msg.pop(_DB_PERSISTED_MARKER, None)
        drop_stale_api_content(msg)
        override = agent._persist_user_message_override if agent is not None else None
        if isinstance(override, list):
            stripped_override, override_dropped = _strip_inline_data_images(override, model=model)
            if override_dropped:
                agent._persist_user_message_override = stripped_override
    return dropped


def _turn_uploads(api_messages: list) -> list[tuple[int, int, str]]:
    """``(message index, part index, data URL)`` of each inline image the user attached this turn
    (only before any assistant reply in the turn)."""
    msg_idx = _turn_upload_message_index(api_messages)
    if msg_idx is None:
        return []
    content = api_messages[msg_idx].get("content")
    parts = content if isinstance(content, list) else ()
    return [
        (msg_idx, i, url) for i, part in enumerate(parts)
        if (url := _part_image_url(part)) and url.startswith("data:")
    ]


def fit_turn_uploads(agent: Any, api_messages: list, error_msg: str, *, resent: bool = False) -> Optional[UploadFit]:
    """Fit this turn's uploads into the byte limit a 413 named (or half the rejected size): each
    upload over its share is re-encoded as JPEG at full resolution, and downscaled only when that
    is not enough. Mutates ``api_messages`` and latches the renditions on non-terminal verdicts.
    ``resent``: this 413 answers our own resend of a ``SHRUNK`` fit, so it is the provider's
    ruling on the uploads (``TURN_TOO_LARGE``). ``None`` when this turn attached no inline image
    the fit may touch (or vision resizer unavailable)."""
    from agent.message_sanitization import serialized_messages_bytes

    store: dict[str, _Rendition] = agent._fitted_image_renditions
    attached = _turn_uploads(api_messages)
    if not attached:
        return None
    # The provider's cap covers the whole request: tool definitions take their bytes off the top.
    fixed = serialized_messages_bytes(agent.tools or [])
    before = serialized_messages_bytes(api_messages) + fixed
    if resent:
        logger.info("request-bytes fit: fitted uploads rejected again, %d bytes", before)
        return UploadFit(Fit.TURN_TOO_LARGE, 0, before, before, None)
    latched_digests = {r.digest for r in store.values()}
    uploads = [u for u in attached if _url_digest(u[2]) not in latched_digests]
    if not uploads:
        return None
    limit = quoted_limit(before, parse_byte_limit(error_msg))
    plan = plan_fit(before, [len(url) for *_, url in uploads], limit)
    if not plan.caps:
        return UploadFit(Fit.TEXT_BOUND, 0, before, before, limit)
    try:
        from tools.vision_tools import _import_pillow_for_resize, _resize_image_for_vision
    except ImportError as exc:
        logger.warning(
            "request-bytes fit: vision_tools unavailable (%s) — install Pillow to enable local image shrinking",
            exc,
        )
        return None
    if _import_pillow_for_resize() is None:
        logger.warning(
            "request-bytes fit: Pillow unavailable — install Pillow to enable local image shrinking"
        )
        return None

    def _fit(job: tuple[tuple[int, int, str], int]) -> Optional[str]:
        (_, _, url), cap = job
        if len(url) <= cap:
            return None
        try:
            fitted = _reencode_data_url(url, _resize_image_for_vision, max_base64_bytes=cap, force_jpeg=True)
        except Exception:  # one bad upload must not sink the fit of the others
            logger.warning("request-bytes fit: re-encode failed", exc_info=True)
            return None
        return fitted if fitted and len(fitted) < len(url) else None

    jobs = list(zip(uploads, plan.caps))
    with ThreadPoolExecutor(max_workers=min(_FIT_WORKERS, len(jobs))) as pool:
        fitted = list(pool.map(_fit, jobs))
    by_message: dict[int, dict[int, str]] = {}
    latched_pairs: list[tuple[str, str]] = []
    upload_bytes = 0
    for (msg_idx, part_idx, url), new_url in zip(uploads, fitted):
        if new_url:
            by_message.setdefault(msg_idx, {})[part_idx] = new_url
            latched_pairs.append((url, new_url))
            upload_bytes += len(new_url)
        else:
            upload_bytes += len(url)
    for msg_idx, replacements in by_message.items():
        _replace_parts(api_messages[msg_idx], replacements)
    count = len(latched_pairs)
    after = serialized_messages_bytes(api_messages) + fixed
    # Compaction removes neither the uploads (fitted now or in an earlier turn) nor the tools.
    kept = sum(len(url) for *_, url in attached) - sum(len(url) for *_, url in uploads)
    verdict = settle_fit(plan, request_bytes=after, floor_bytes=upload_bytes + kept + fixed, changed=count > 0)
    if verdict is not Fit.TURN_TOO_LARGE and latched_pairs:
        for url, new_url in latched_pairs:
            _latch_rendition(agent, url, new_url)
    logger.info("request-bytes fit: %s, %d of %d upload(s) re-encoded, %d → %d bytes (limit %s)",
                verdict.value, count, len(uploads), before, after, limit)
    return UploadFit(verdict, count, before, after, limit)
