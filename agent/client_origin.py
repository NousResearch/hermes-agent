"""Per-message client origin normalization, delta marker injection, and turn context tracking."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

CLIENT_ORIGIN_KEY = "client_origin"
COMPACTION_LAST_ORIGIN_KEY = "compaction_last_origin"
DEFAULT_INPUT_KIND = "text"

_CLIENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_INPUT_KIND_ALIASES: dict[str, str] = {
    "text": "text",
    "keyboard": "text",
    "voice": "voice",
    "mic": "voice",
}
_INFLIGHT_TASK_RESTATEMENT_KEY = "compaction_inflight_task_restatement"
_ALLOWED_WIRE_KEYS = frozenset({"client_id", "input_kind", "device_label"})
_DEVICE_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9 ._-]{0,31}$")
# Shared with the generated TypeScript contract (scripts/gen_gateway_contracts.py).
CLIENT_ORIGIN_WIRE_KEYS: tuple[str, ...] = ("client_id", "input_kind", "device_label")
CLIENT_ID_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,31}$"
DEVICE_LABEL_PATTERN = r"^[a-z0-9][a-z0-9 ._-]{0,31}$"
INPUT_KIND_ALIASES: dict[str, str] = dict(_INPUT_KIND_ALIASES)
_HUMAN_DISPLAY_KINDS = (None, "steer")
_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})


def normalize_wire_origin(raw: Any, *, voice_hint: bool = False) -> dict[str, str] | None:
    """Validate and normalize a wire ``client_origin`` payload.

    Returns ``None`` when *raw* is ``None``, or ``{"client_id": ..., "input_kind": ...}``.
    Raises ``ValueError`` for malformed payloads.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("client_origin must be a mapping")
    unknown_keys = set(raw.keys()) - _ALLOWED_WIRE_KEYS
    if unknown_keys:
        raise ValueError(f"unexpected client_origin keys: {sorted(unknown_keys)}")

    raw_id = raw.get("client_id")
    if not isinstance(raw_id, str) or "\n" in raw_id or "\r" in raw_id:
        raise ValueError("client_id must be a single-line string")
    client_id = raw_id.strip().lower()
    if not _CLIENT_ID_RE.match(client_id):
        raise ValueError("client_id failed format validation")

    raw_kind = raw.get("input_kind")
    if raw_kind is None or (isinstance(raw_kind, str) and raw_kind.strip() == "" and "\n" not in raw_kind and "\r" not in raw_kind):
        input_kind = "voice" if voice_hint else DEFAULT_INPUT_KIND
    elif isinstance(raw_kind, str) and "\n" not in raw_kind and "\r" not in raw_kind:
        kind_norm = raw_kind.strip().lower()
        if kind_norm not in _INPUT_KIND_ALIASES:
            raise ValueError(f"unsupported input_kind: {raw_kind!r}")
        input_kind = _INPUT_KIND_ALIASES[kind_norm]
    else:
        raise ValueError("input_kind must be a valid string or null")

    raw_label = raw.get("device_label")
    normalized: dict[str, str] = {"client_id": client_id, "input_kind": input_kind}
    if raw_label is not None:
        if not isinstance(raw_label, str) or "\n" in raw_label or "\r" in raw_label:
            raise ValueError("device_label must be a single-line string")
        # Collapse runs of whitespace so "Pixel   8" and "pixel 8" are one label, not two.
        label = " ".join(raw_label.strip().lower().split())
        if label:
            if not _DEVICE_LABEL_RE.match(label):
                raise ValueError("device_label failed format validation")
            normalized["device_label"] = label
    return normalized


def origin_tuple(origin: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return ``(client_id, input_kind, device_label)`` for an explicit origin.

    Only called for rows that declared an origin (extraction already normalized it), so
    there is no ``unknown`` sentinel and no fallback tuple. The label is part of the tuple
    because two installs of one app (phone and tablet) are different surfaces to the person
    reading the marker.
    """
    normalized = normalize_wire_origin(origin)
    if normalized is None:
        raise ValueError("origin_tuple requires an explicit origin")
    return (normalized["client_id"], normalized["input_kind"], normalized.get("device_label", ""))


def format_origin_marker(origin: tuple[str, ...]) -> str:
    """Format a normalized ``(client_id, input_kind[, device_label])`` tuple as a wire prefix marker."""
    client_id = origin[0]
    input_kind = origin[1] if len(origin) > 1 else DEFAULT_INPUT_KIND
    device_label = origin[2] if len(origin) > 2 else ""
    surface = f"{client_id} · {device_label}" if device_label else client_id
    return f"[client: {surface} | {input_kind}]"


def _extract_origin_field(msg: Any, key: str) -> dict[str, str] | None:
    if not isinstance(msg, Mapping):
        return None
    meta = msg.get("display_metadata")
    if not isinstance(meta, Mapping):
        return None
    raw = meta.get(key)
    if raw is None:
        return None
    try:
        return normalize_wire_origin(raw)
    except ValueError:
        return None


def extract_message_origin(msg: Mapping[str, Any]) -> dict[str, str] | None:
    """Return normalized ``client_origin`` from *msg*'s ``display_metadata``, or ``None``."""
    return _extract_origin_field(msg, CLIENT_ORIGIN_KEY)


def extract_compaction_last_origin(msg: Mapping[str, Any]) -> dict[str, str] | None:
    """Return normalized ``compaction_last_origin`` from *msg*'s ``display_metadata``, or ``None``."""
    return _extract_origin_field(msg, COMPACTION_LAST_ORIGIN_KEY)


def _is_merged_summary_carrier(msg: Any) -> bool:
    """True for a summary row that is a merged summary+tail carrier rather than a standalone handoff."""
    if not isinstance(msg, Mapping) or not msg.get("_compressed_summary"):
        return False
    from session_rules.turns import (
        _MERGED_SUMMARY_DELIMITER,
        _SUMMARY_END_MARKER,
        _content_text_for_contains,
    )

    content = msg.get("content")
    text = _content_text_for_contains(content)
    if _MERGED_SUMMARY_DELIMITER in text:
        return True
    marker_idx = text.find(_SUMMARY_END_MARKER)
    return marker_idx >= 0 and bool(text[marker_idx + len(_SUMMARY_END_MARKER):].strip())


def _is_human_origin_row(msg: Any) -> bool:
    if not isinstance(msg, Mapping) or msg.get("role") != "user":
        return False
    if msg.get("_compressed_summary"):
        return False
    meta = msg.get("display_metadata")
    if isinstance(meta, Mapping) and meta.get(_INFLIGHT_TASK_RESTATEMENT_KEY):
        return False
    return msg.get("display_kind") in _HUMAN_DISPLAY_KINDS


def _has_any_origin_metadata(messages: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        extract_message_origin(m) is not None or extract_compaction_last_origin(m) is not None
        for m in messages
    )


def last_known_origin(messages: Sequence[Mapping[str, Any]]) -> dict[str, str] | None:
    """Walk backwards over *messages* for the latest explicitly declared human or compaction-carried origin.

    Untagged rows and merged summary carriers are skipped for carry purposes; nothing is ever
    fabricated. Returns ``None`` when no message in *messages* carries explicit origin metadata.
    """
    for msg in reversed(messages):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("_compressed_summary"):
            origin = extract_message_origin(msg)
            if origin is not None:
                return origin
            if _is_merged_summary_carrier(msg):
                continue
            carried = extract_compaction_last_origin(msg)
            if carried is not None:
                return carried
            continue
        if _is_human_origin_row(msg):
            origin = extract_message_origin(msg)
            if origin is not None:
                return origin
    return None


def attach_compaction_last_origin(
    messages: Sequence[Mapping[str, Any]],
    end_idx: int,
    compressed: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Carry ``last_known_origin(messages[:end_idx])`` onto the summary row in *compressed*."""
    carried = last_known_origin(messages[:end_idx])
    if carried is None:
        return compressed
    for msg in compressed:
        if isinstance(msg, dict) and msg.get("_compressed_summary"):
            existing_meta = msg.get("display_metadata")
            msg["display_metadata"] = {
                **(existing_meta if isinstance(existing_meta, dict) else {}),
                COMPACTION_LAST_ORIGIN_KEY: dict(carried),
            }
            break
    return compressed


def _prepend_marker_to_text(text: str, marker: str) -> str:
    if text == marker or text.startswith(marker + "\n"):
        return text
    return f"{marker}\n{text}" if text else marker


def _marked(content: Any, marker: str) -> bool:
    if isinstance(content, str):
        return content == marker or content.startswith(marker + "\n")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") in _TEXT_PART_TYPES and isinstance(item.get("text"), str):
                return item["text"] == marker or item["text"].startswith(marker + "\n")
    if isinstance(content, dict):
        if content.get("type") in _TEXT_PART_TYPES and isinstance(content.get("text"), str):
            text = content["text"]
            return text == marker or text.startswith(marker + "\n")
        inner = content.get("content")
        if isinstance(inner, (list, str)):
            return _marked(inner, marker)
    return False


def _prepend_marker_to_content(content: Any, marker: str) -> Any:
    if isinstance(content, str):
        return _prepend_marker_to_text(content, marker)
    if isinstance(content, list):
        cloned = list(content)
        for idx, item in enumerate(cloned):
            if isinstance(item, dict) and item.get("type") in _TEXT_PART_TYPES and isinstance(item.get("text"), str):
                cloned[idx] = {**item, "text": _prepend_marker_to_text(item["text"], marker)}
                return cloned
        cloned.insert(0, {"type": "text", "text": marker})
        return cloned
    if isinstance(content, dict):
        if content.get("type") in _TEXT_PART_TYPES and isinstance(content.get("text"), str):
            return {**content, "text": _prepend_marker_to_text(content["text"], marker)}
        inner = content.get("content")
        if isinstance(inner, (list, str)):
            return {**content, "content": _prepend_marker_to_content(inner, marker)}
        if isinstance(content.get("text"), str):
            return {**content, "text": _prepend_marker_to_text(content["text"], marker)}
        # Unknown provider block dict: preserve its payload as a part rather than
        # replacing it with the marker string.
        return [{"type": "text", "text": marker}, content]
    return marker


def _prepend_marker_to_wire(wire_msg: dict[str, Any], marker: str) -> None:
    content = wire_msg.get("content")
    if content is None:
        wire_msg["content"] = marker
        return
    if _marked(content, marker):
        return
    wire_msg["content"] = _prepend_marker_to_content(content, marker)


def compute_client_origin_markers(
    source_messages: Sequence[Mapping[str, Any]],
) -> list[str | None]:
    """Return the transition marker to prepend to each source row, or ``None``.

    The plan is derived from persisted metadata only; appending later rows never changes an
    earlier row's marker. A merged summary carrier prefers its own ``client_origin`` over the
    carried ``compaction_last_origin``; an untagged merged carrier's human tail is an untagged row
    (no carried marker, resets the chain), while a standalone summary announces the carry. An
    untagged human row resets the delta chain.
    """
    if not _has_any_origin_metadata(source_messages):
        return [None] * len(source_messages)

    prev_origin: tuple[str, ...] | None = None
    markers: list[str | None] = []
    for src in source_messages:
        marker: str | None = None
        if isinstance(src, Mapping):
            if src.get("_compressed_summary"):
                marker_origin = extract_message_origin(src)
                if marker_origin is None and not _is_merged_summary_carrier(src):
                    marker_origin = extract_compaction_last_origin(src)
                elif marker_origin is None and src.get("role") == "user":
                    # A merged summary+tail carrier whose tail is an untagged human row is that
                    # human row: no carried marker, and it resets the delta chain.
                    prev_origin = None
                if marker_origin is not None:
                    curr = origin_tuple(marker_origin)
                    if curr != prev_origin:
                        marker = format_origin_marker(curr)
                        prev_origin = curr
            elif _is_human_origin_row(src):
                origin = extract_message_origin(src)
                if origin is None:
                    prev_origin = None
                else:
                    curr = origin_tuple(origin)
                    if curr != prev_origin:
                        marker = format_origin_marker(curr)
                        prev_origin = curr
        markers.append(marker)
    return markers


def client_origin_marker_at(
    source_messages: Sequence[Mapping[str, Any]], index: int,
) -> str | None:
    """Transition marker for one source row, or ``None`` when unchanged/untagged."""
    if index < 0 or index >= len(source_messages):
        return None
    return compute_client_origin_markers(source_messages)[index]


def apply_client_origin_markers(
    source_messages: Sequence[Mapping[str, Any]],
    api_messages: list[dict[str, Any]],
) -> None:
    """Inject transition-only ``[client: <id> | <kind>]`` markers onto wire clones in place.

    No-op when *source_messages* has zero origin metadata anywhere, preserving legacy prompt bytes.
    """
    markers = compute_client_origin_markers(source_messages)
    for src, wire, marker in zip(source_messages, api_messages, markers):
        if marker is None or not isinstance(wire, dict):
            continue
        _prepend_marker_to_wire(wire, marker)


def resolve_current_turn_origin(
    messages: Sequence[Mapping[str, Any]],
    current_turn_user_idx: int | None = None,
) -> dict[str, str] | None:
    """Resolve the active turn's explicit normalized client origin from *messages*.

    Row-local: a valid current index returns that row's own explicit ``client_origin`` (even when
    the row is hidden or machinery), and ``None`` when the row itself declares none — never an
    older human row's origin. Without an index, scan history for the latest explicit origin.
    There is no platform fallback and no ``unknown`` sentinel.
    """
    if current_turn_user_idx is not None and 0 <= current_turn_user_idx < len(messages):
        return extract_message_origin(messages[current_turn_user_idx])

    return last_known_origin(messages)
