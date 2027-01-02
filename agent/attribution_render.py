"""Opt-in attribution prefixes rendered from stored ``display_metadata`` at request assembly.

The attribution chain persists a ``display_metadata`` dict on every user row
(``platform``, ``chat_type``, ``user_name``, ``chat_name``, ``origin``, ``is_bot``, …). That field is
persistence-only: the request builder strips it from every outgoing copy, so after a
compaction or in a merged session the model reads rows with no idea which room or person
a line came from. This module renders a compact prefix in front of user rows at request
assembly — derived from the stored ``display_metadata`` every call, never written into
``content`` — so the stored transcript stays clean, the prefix applies to existing
history retroactively, and the exact same row renders the same prefix every turn (the
prompt-cache prefix holds).

Config (config.yaml; OFF by default because it changes what the model sees)::

    attribution:
      render: true
      fields: [platform, chat_type, user_name, chat_name, origin]

``fields`` is a positive allowlist; only these known attribution keys are ever rendered
(a vetoed turn's ``withheld_prompt`` and other sealed ``display_metadata`` internals can
never appear).
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional, Sequence

DEFAULT_FIELDS: tuple[str, ...] = ("platform", "chat_type", "user_name", "chat_name", "origin")

_PLATFORM_SHORT = {
    "telegram": "tg",
    "discord": "dc",
    "slack": "sl",
    "whatsapp": "wa",
    "cli": "cli",
    "homeassistant": "ha",
}

# A leading message timestamp as rendered by gateway.message_timestamps
# ("[Tue 2026-04-28 13:40:53 CEST] ") or the older ISO form.
_LEADING_TS_RE = re.compile(
    r"^\[(?:[A-Z][a-z]{2} \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?: [^\]]+)?|\d{4}-\d{2}-\d{2}T[^\]]+)\]\s*"
)


def attribution_settings(config: Any) -> tuple[bool, tuple[str, ...]]:
    """``(render_enabled, fields)`` from the ``attribution`` config block (off by default)."""
    block = config.get("attribution") if isinstance(config, dict) else None
    if not isinstance(block, dict):
        return False, DEFAULT_FIELDS
    enabled = block.get("render", block.get("enabled", False))
    fields = block.get("fields")
    if not isinstance(fields, (list, tuple)) or not fields:
        fields = DEFAULT_FIELDS
    return bool(enabled), tuple(str(f) for f in fields)


def render_attribution_prefix(ann: Any, fields: Sequence[str] = DEFAULT_FIELDS) -> str:
    """Compact attribution tag for a row, e.g. ``[tg·group·Alice·Room] `` (trailing space)."""
    if not isinstance(ann, dict) or not ann:
        return ""
    parts: list[str] = []
    if "platform" in fields:
        platform = str(ann.get("platform") or "")
        if platform:
            parts.append(_PLATFORM_SHORT.get(platform, platform[:2]))
    if "chat_type" in fields and ann.get("chat_type"):
        parts.append(str(ann["chat_type"]))
    user_name = str(ann.get("user_name") or "")
    if "user_name" in fields and user_name:
        parts.append(user_name)
    chat_name = str(ann.get("chat_name") or "")
    if "chat_name" in fields and chat_name and chat_name != user_name:
        parts.append(chat_name)
    origin = ann.get("origin")
    if "origin" in fields and origin and origin != "text":
        parts.append(str(origin))
    if "is_bot" in fields and ann.get("is_bot"):
        parts.append("bot")
    if not parts:
        return ""
    return "[" + "·".join(parts) + "] "


def _split_timestamp(content: str) -> tuple[str, str]:
    """``(leading timestamp, rest)`` — the timestamp is added before the request is sent."""
    match = _LEADING_TS_RE.match(content or "")
    if match:
        return content[: match.end()], content[match.end():]
    return "", content or ""


def _prefix_candidates(
    conversation_messages: Iterable[Any], fields: Sequence[str]
) -> list[list[Any]]:
    """``[stored_body, prefix, used]`` for user rows whose display_metadata renders a prefix."""
    out: list[list[Any]] = []
    for message in conversation_messages or ():
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content:
            continue
        prefix = render_attribution_prefix(message.get("display_metadata"), fields)
        if not prefix:
            continue
        body = _split_timestamp(content)[1].strip() or content
        out.append([body, prefix, False])
    return out


def apply_attribution_prefixes(
    api_messages: Sequence[Any],
    conversation_messages: Iterable[Any],
    fields: Sequence[str] = DEFAULT_FIELDS,
) -> Optional[list[Any]]:
    """Return a new request list with attribution prefixes on matched user rows, or None.

    The request copy is not byte-identical to the stored row: a message timestamp is
    prepended on the gateway path (and ephemeral plugin context may be appended), so the
    match is on the timestamp-stripped body as a prefix of the request text. The prefix is
    inserted *after* the leading timestamp so leading-timestamp parsers keep working, and
    an already-prefixed row is left alone (idempotent). Fails open: None means untouched.
    """
    try:
        candidates = _prefix_candidates(conversation_messages, fields)
        if not candidates:
            return None
        changed = False
        out: list[Any] = []
        for message in api_messages or ():
            replacement = None
            if (
                isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(message.get("content"), str)
            ):
                content = message["content"]
                ts, body = _split_timestamp(content)
                for candidate in candidates:
                    if candidate[2]:
                        continue
                    stored, prefix = candidate[0], candidate[1]
                    if body.startswith(prefix):
                        candidate[2] = True  # already rendered this call
                        break
                    text = body.strip()
                    if text == stored or text.startswith(stored):
                        candidate[2] = True
                        if prefix and not body.startswith(prefix):
                            new_message = dict(message)
                            new_message["content"] = ts + prefix + body
                            replacement = new_message
                            changed = True
                        break
            out.append(replacement if replacement is not None else message)
        return out if changed else None
    except Exception:  # pragma: no cover — render is cosmetic; never fail a request
        return None
