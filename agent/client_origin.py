"""Per-message client origin normalization, delta marker injection, and turn context tracking."""

from __future__ import annotations

from contextvars import ContextVar, Token
import re
from typing import Any, Mapping, Sequence

CLIENT_ORIGIN_KEY = "client_origin"
COMPACTION_LAST_ORIGIN_KEY = "compaction_last_origin"
UNKNOWN_CLIENT_ID = "unknown"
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
_HUMAN_DISPLAY_KINDS = (None, "steer")

_current_turn_origin: ContextVar[dict[str, str] | None] = ContextVar(
    "current_turn_origin", default=None
)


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


def origin_tuple(origin: Mapping[str, Any] | None) -> tuple[str, str, str]:
    """Return ``(client_id, input_kind, device_label)``, defaulting missing or invalid origins to
    unknown/text and no label. The label is part of the tuple because two installs of one app
    (phone and tablet) are different surfaces to the person reading the marker."""
    if origin is None:
        return (UNKNOWN_CLIENT_ID, DEFAULT_INPUT_KIND, "")
    try:
        normalized = normalize_wire_origin(origin)
    except ValueError:
        return (UNKNOWN_CLIENT_ID, DEFAULT_INPUT_KIND, "")
    if normalized is None:
        return (UNKNOWN_CLIENT_ID, DEFAULT_INPUT_KIND, "")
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
    """Walk backwards over *messages* for the latest human or compaction-carried origin.

    Returns ``None`` only when no message in *messages* carries any origin metadata.
    """
    if not _has_any_origin_metadata(messages):
        return None
    for msg in reversed(messages):
        if not isinstance(msg, Mapping):
            continue
        if _is_human_origin_row(msg):
            origin = extract_message_origin(msg)
            return origin if origin is not None else {
                "client_id": UNKNOWN_CLIENT_ID,
                "input_kind": DEFAULT_INPUT_KIND,
            }
        if msg.get("_compressed_summary"):
            carried = extract_compaction_last_origin(msg)
            if carried is not None:
                return carried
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


def _prepend_marker_to_wire(wire_msg: dict[str, Any], marker: str) -> None:
    content = wire_msg.get("content")
    if isinstance(content, str):
        wire_msg["content"] = f"{marker}\n{content}" if content else marker
        return
    if isinstance(content, list):
        cloned = list(content)
        for idx, item in enumerate(cloned):
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                text = item["text"]
                cloned[idx] = {**item, "text": f"{marker}\n{text}" if text else marker}
                wire_msg["content"] = cloned
                return
        cloned.insert(0, {"type": "text", "text": marker})
        wire_msg["content"] = cloned
        return
    if content is None:
        wire_msg["content"] = marker


def apply_client_origin_markers(
    source_messages: Sequence[Mapping[str, Any]],
    api_messages: list[dict[str, Any]],
) -> None:
    """Inject transition-only ``[client: <id> | <kind>]`` markers onto wire clones in place.

    No-op when *source_messages* has zero origin metadata anywhere, preserving legacy prompt bytes.
    """
    if not _has_any_origin_metadata(source_messages):
        return

    prev_origin: tuple[str, ...] | None = None
    for src, wire in zip(source_messages, api_messages):
        if not isinstance(src, Mapping) or not isinstance(wire, dict):
            continue
        if src.get("_compressed_summary"):
            carried = extract_compaction_last_origin(src)
            if carried is not None:
                curr_carried = origin_tuple(carried)
                if curr_carried != prev_origin:
                    _prepend_marker_to_wire(wire, format_origin_marker(curr_carried))
                    prev_origin = curr_carried
            row_origin = extract_message_origin(src)
            if row_origin is not None:
                curr_row = origin_tuple(row_origin)
                if curr_row != prev_origin:
                    _prepend_marker_to_wire(wire, format_origin_marker(curr_row))
                    prev_origin = curr_row
            continue

        if _is_human_origin_row(src):
            curr = origin_tuple(extract_message_origin(src))
            if curr != prev_origin:
                _prepend_marker_to_wire(wire, format_origin_marker(curr))
                prev_origin = curr


def _fallback_origin(fallback_platform: str | None) -> dict[str, str]:
    if fallback_platform:
        try:
            normalized = normalize_wire_origin({"client_id": fallback_platform})
            if normalized is not None:
                return normalized
        except ValueError:
            pass
    return {"client_id": UNKNOWN_CLIENT_ID, "input_kind": DEFAULT_INPUT_KIND}


def resolve_current_turn_origin(
    messages: Sequence[Mapping[str, Any]],
    current_turn_user_idx: int | None = None,
    *,
    fallback_platform: str | None = None,
) -> dict[str, str]:
    """Resolve the active turn's normalized client origin from *messages*."""
    if current_turn_user_idx is not None and 0 <= current_turn_user_idx < len(messages):
        msg = messages[current_turn_user_idx]
        if _is_human_origin_row(msg):
            origin = extract_message_origin(msg)
            return origin if origin is not None else _fallback_origin(fallback_platform)
        known = last_known_origin(messages[: current_turn_user_idx + 1])
        if known is not None:
            return known
        return _fallback_origin(fallback_platform)

    known = last_known_origin(messages)
    if known is not None:
        return known
    return _fallback_origin(fallback_platform)


def get_current_turn_origin() -> dict[str, str] | None:
    """Return the current turn's client origin from the active contextvar."""
    return _current_turn_origin.get()


def set_current_turn_origin(origin: dict[str, str] | None) -> Token[dict[str, str] | None]:
    """Bind the current turn's client origin in the active contextvar."""
    return _current_turn_origin.set(origin)


def reset_current_turn_origin(token: Token[dict[str, str] | None]) -> None:
    """Restore the previous client origin contextvar state using *token*."""
    _current_turn_origin.reset(token)
