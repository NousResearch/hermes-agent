"""The model-facing wrapper of a cron report delivered into a Bot Chat, and its display projection."""

from __future__ import annotations

from typing import Any

from session_rules.display_kinds import (
    INTERNAL_NOTIFICATION_DISPLAY_KIND, NOTICE_PRESENTATION, PRESENTATION_KEY, USER_PRESENTATION,
)

_PREFIX = '[Cronjob "'
_HEADER_END = (
    '" output — scheduled job, not the user. Review it, act on anything that needs action, and '
    "summarize for the chat.]\n\n"
)


def wrap_cron_brief(job_name: str, content: str) -> str:
    return f"{_PREFIX}{job_name}{_HEADER_END}{content}"


def _split(message: dict[str, Any]) -> tuple[str, str, Any] | None:
    """``(title, report, declared presentation)`` of a stored cron report row, None for any other row."""
    content = message.get("content")
    if (message.get("role") != "user" or message.get("display_kind") != INTERNAL_NOTIFICATION_DISPLAY_KIND
            or not isinstance(content, str) or not content.startswith(_PREFIX)):
        return None
    name, found, body = content[len(_PREFIX):].partition(_HEADER_END)
    metadata = message.get("display_metadata")
    declared = metadata.get(PRESENTATION_KEY) if isinstance(metadata, dict) else None
    return (f'Cronjob "{name}" output', body, declared) if found and body.strip() else None


def is_undeclared_cron_brief(message: dict[str, Any]) -> bool:
    """A row worded like a report that declares no author. The words prove nothing: see ``cron.bot_chat_provenance``."""
    parts = _split(message)
    return parts is not None and parts[2] is None


def cron_notice_view(message: dict[str, Any]) -> dict[str, Any] | None:
    """A display copy of a declared cron notice: the report as content, its title as ``display_text``.
    None for any other row; an undeclared (older) one keeps its stored rendering."""
    parts = _split(message)
    if parts is None or parts[2] != NOTICE_PRESENTATION:
        return None
    return {**message, "content": parts[1],
            "display_metadata": {**message["display_metadata"], "display_text": parts[0]}}


def cron_reply_view(message: dict[str, Any]) -> dict[str, Any]:
    """The row for API clients, which know no notices: the report as the bot's own message."""
    parts = _split(message)
    if parts is None or parts[2] == USER_PRESENTATION:
        return message
    return {**message, "role": "assistant", "content": parts[1]}
