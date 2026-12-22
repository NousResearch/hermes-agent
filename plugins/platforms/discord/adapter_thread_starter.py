"""Format the parent message of a message-started Discord thread as prompt context.

Discord opens such a thread with a ``THREAD_STARTER_MESSAGE`` system message (type 21) that has
no content of its own and only points back at the parent-channel message. Alert bots put most of
the useful payload in embeds, so the formatter keeps content, embed titles/descriptions and fields
in that order and bounds the result. Anything left out is named in the text (omitted embed fields,
embeds, or trailing lines), never dropped silently.
"""
from __future__ import annotations

import re
from typing import Any, Optional

THREAD_STARTER_HEADER = "[Thread started from Discord message]"
THREAD_STARTER_MAX_CHARS = 1800
_MAX_EMBEDS = 3
_MAX_FIELDS_PER_EMBED = 8
_MAX_ATTACHMENTS = 5


def _message_type_value(message_type: Any) -> Optional[int]:
    """Stable integer value for discord.py ``MessageType``-like objects."""
    value = getattr(message_type, "value", message_type)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_thread_starter_message(message: Any) -> bool:
    """True for Discord ``THREAD_STARTER_MESSAGE`` system messages (int value or enum name)."""
    message_type = getattr(message, "type", None)
    if _message_type_value(message_type) == 21:
        return True
    return str(getattr(message_type, "name", "")).lower() == "thread_starter_message"


def _obj_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _compact(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _fit_lines(lines: list[str], max_chars: int) -> str:
    """Join ``lines`` within ``max_chars``, dropping whole trailing lines and saying how many."""
    context = "\n".join(lines)
    if len(context) <= max_chars:
        return context
    kept: list[str] = []
    for index, line in enumerate(lines):
        omitted = len(lines) - index
        marker = f"[{omitted} more context line{'s' if omitted != 1 else ''} omitted]"
        if len("\n".join([*kept, line, marker])) > max_chars:
            return "\n".join([*kept, marker])
        kept.append(line)
    return "\n".join(kept)  # pragma: no cover - the full join already exceeded max_chars


def format_thread_starter_context(message: Any, *, max_chars: int = THREAD_STARTER_MAX_CHARS) -> str:
    """Prompt context for a Discord message's content/embed payload, or ``""`` when it has none.

    Bounded: the first 3 embeds and the first 8 fields of each are included, with omitted counts
    noted inline, and lines past ``max_chars`` are replaced by an omitted-lines marker.
    """
    if message is None:
        return ""
    lines: list[str] = [THREAD_STARTER_HEADER]
    author = getattr(message, "author", None)
    author_name = (
        getattr(author, "display_name", None) or getattr(author, "name", None) or getattr(author, "global_name", None)
    )
    if author_name:
        lines.append(f"author: {author_name}{' [bot]' if getattr(author, 'bot', False) else ''}")
    content = getattr(message, "clean_content", None) or getattr(message, "content", None)
    if content:
        lines.append(f"content: {_compact(content, 700)}")
    embeds = list(getattr(message, "embeds", None) or [])
    for embed in embeds[:_MAX_EMBEDS]:
        title, description = _obj_value(embed, "title"), _obj_value(embed, "description")
        if title:
            lines.append(f"embed title: {_compact(title, 240)}")
        if description:
            lines.append(f"embed description: {_compact(description, 700)}")
        fields = list(_obj_value(embed, "fields", None) or [])
        for field in fields[:_MAX_FIELDS_PER_EMBED]:
            value = _obj_value(field, "value", "")
            if value:
                lines.append(f"{_compact(_obj_value(field, 'name', 'field'), 120)}: {_compact(value, 500)}")
        if len(fields) > _MAX_FIELDS_PER_EMBED:
            lines.append(f"[{len(fields) - _MAX_FIELDS_PER_EMBED} more embed fields omitted]")
    if len(embeds) > _MAX_EMBEDS:
        lines.append(f"[{len(embeds) - _MAX_EMBEDS} more embeds omitted]")
    attachments = list(getattr(message, "attachments", None) or [])
    if attachments:
        names = [
            getattr(att, "filename", None) or getattr(att, "url", None) or "attachment"
            for att in attachments[:_MAX_ATTACHMENTS]
        ]
        lines.append(f"attachments: {', '.join(names)}")
    lines = [line for line in lines if line.strip()]
    if len(lines) == 1:
        return ""
    return _fit_lines(lines, max_chars)
