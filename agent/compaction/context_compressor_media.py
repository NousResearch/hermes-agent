"""Historical media stripping and outbound tool-image eviction for ``agent/compaction/``.

Pure message-content transforms with zero LLM or durable-store dependencies:
- ``_strip_historical_media``: compaction-time keep-newest image policy over transcript rows.
- ``_retire_stale_tool_result_images``: in-place compaction retirement of older tool images.
- ``evict_stale_outbound_tool_images``: send-path per-request eviction on cloned ``api_messages``.
- ``_summary_part_text`` / ``_image_part_label``: summarizer-facing labels for multimodal parts.
"""

from __future__ import annotations

from typing import Any, Optional

from agent.image_eviction_policy import (
    images_all_within_many_image_limit,
    latched_retire_count,
    outbound_image_retire_count,
)
from session_rules.turns import _IMAGE_PART_TYPES, drop_stale_api_content

_MAX_KEEP_TOOL_IMAGES = 3


def _is_image_part(part: Any) -> bool:
    """True if ``part`` is an image block (``image_url``, ``input_image``, or ``image``)."""
    return isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES


def _content_has_images(content: Any) -> bool:
    """True if a message's ``content`` is a multimodal list with image parts."""
    return isinstance(content, list) and any(_is_image_part(p) for p in content)


def _replace_image_parts(parts: Any, placeholder: str) -> Optional[list[Any]]:
    """New parts list with every image part replaced by a text placeholder; None if no images."""
    if not isinstance(parts, list) or not any(_is_image_part(p) for p in parts):
        return None
    return [{"type": "text", "text": placeholder} if _is_image_part(p) else p for p in parts]


def _tool_result_parts(content: Any) -> Any:
    """Part list of a tool-result body, unwrapping the ``_multimodal`` envelope."""
    return content.get("content") if isinstance(content, dict) and content.get("_multimodal") else content


def _tool_content_has_images(content: Any) -> bool:
    """True when a tool-result body (part list or ``_multimodal`` envelope) carries images."""
    return _content_has_images(_tool_result_parts(content))


def _rewritten(msg: dict[str, Any], content: Any) -> dict[str, Any]:
    """Copy of ``msg`` carrying ``content``; drops the stale ``api_content`` sidecar so replay can't resend it."""
    new_msg = {**msg, "content": content}
    drop_stale_api_content(new_msg)
    return new_msg


def _strip_images_from_tool_msg(msg: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Copy of a tool message with image payloads replaced (stale ``api_content`` dropped); ``None`` if nothing to strip."""
    content = msg.get("content")
    if isinstance(content, dict) and content.get("_multimodal"):
        summary = content.get("text_summary") or "[screenshot removed to save context]"
        return _rewritten(msg, f"[screenshot removed] {str(summary)[:200]}")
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
    parts = _tool_result_parts(msg.get("content"))
    if not isinstance(parts, list):
        return []
    sources: list[str] = []
    for p in parts:
        if not _is_image_part(p):
            continue
        image_url = p.get("image_url")
        source = p.get("source")
        data = (
            (image_url.get("url") if isinstance(image_url, dict) else image_url)
            or (source.get("data") if isinstance(source, dict) else None)
        )
        sources.append(data if isinstance(data, str) else "")
    return sources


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

    def _newest(role: str, has_images) -> int:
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
        if msg.get("role") == "tool" and isinstance(content, dict) and content.get("_multimodal"):
            return _strip_images_from_tool_msg(msg) if _tool_content_has_images(content) else None
        return _rewritten(msg, _strip_images_from_content(content)) if _content_has_images(content) else None

    result = [(_stripped(i, msg), msg) for i, msg in enumerate(messages)]
    if all(new is None for new, _ in result):
        return messages
    return [msg if new is None else new for new, msg in result]


def _image_part_label(part: dict[str, Any]) -> str:
    """Short summarizer label for an image part: http(s) URLs kept as a handle, ``data:`` URLs collapse to ``[image]``."""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = str(url.get("url") or "")
    elif not isinstance(url, str):
        url = part.get("url")
    return f"[image: {url}]" if isinstance(url, str) and url.startswith(("http://", "https://")) else "[image]"


def _summary_part_text(part: Any) -> str:
    """Summarizer-facing text of one content part; non-text parts keep a marker so content is known to exist."""
    if isinstance(part, str):
        return part
    ptype = part.get("type")
    if ptype == "text":
        return part.get("text", "")
    return _image_part_label(part) if ptype in _IMAGE_PART_TYPES else f"[{ptype or 'attachment'}]"
