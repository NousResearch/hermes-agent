"""Readable text of a Discord message for agent context (inbound, reply quote, history backfill).

Discord leaves ``content`` empty in two common shapes: a forward keeps its text and files in
``message_snapshots``, and bot alerts / error relays carry their whole payload in embeds.
Every reader of another message's text goes through :func:`message_text`, so those shapes
read the same on the trigger message, the replied-to message and the backfilled history.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any, Callable, Optional

from agent.context_references import inert_references

FORWARD_PREFIX = "[Forwarded] "


def embed_text(obj: Any) -> str:
    """Flatten a message's (or snapshot's) embeds: title, description, fields, footer."""
    parts: list[str] = []
    for embed in getattr(obj, "embeds", None) or []:
        parts.extend(str(v) for v in (getattr(embed, "title", None), getattr(embed, "description", None)) if v)
        for field in getattr(embed, "fields", None) or []:
            line = f"{getattr(field, 'name', None) or ''}: {getattr(field, 'value', None) or ''}".strip(": ").strip()
            if line:
                parts.append(line)
        footer = getattr(getattr(embed, "footer", None), "text", None)
        if footer:
            parts.append(str(footer))
    return "\n".join(parts).strip()


def snapshot_attachments(msg: Any) -> list:
    """Files a forward carries inside its snapshots (the wrapper's own ``attachments`` is empty)."""
    return [a for snap in getattr(msg, "message_snapshots", None) or [] for a in getattr(snap, "attachments", None) or []]


def quoted_forward_files(replied_to: Any) -> list:
    """The files of a forward the user replied to, minus audio: it would be transcribed as the user's words."""
    return [a for a in snapshot_attachments(replied_to) if not (getattr(a, "content_type", None) or "").startswith("audio/")]


def message_text(msg: Any, *, clean: bool = True, embeds: bool = True) -> str:
    """The message's own text, else its forwarded text (marked), else its embed text."""
    own = (getattr(msg, "clean_content", None) if clean else None) or getattr(msg, "content", None) or ""
    if own.strip():
        return own
    parts = [(getattr(snap, "content", None) or "").strip() or embed_text(snap)
             for snap in getattr(msg, "message_snapshots", None) or []]
    forwarded = "\n".join(filter(None, parts))
    return f"{FORWARD_PREFIX}{forwarded}" if forwarded else embed_text(msg) if embeds else ""


def borrowed_text(message: Any) -> str:
    """The forward or alert text that stands in for the sender's empty message, else "". Someone else
    wrote it: its ``@`` references stay literal, and the caller keeps it from controlling the gateway."""
    if message.content.strip():
        return ""
    return inert_references(message_text(message, clean=False).removeprefix(FORWARD_PREFIX).strip())


def is_reply(message: Any) -> bool:
    """A forward also fills ``message.reference`` (type forward) with the ORIGINAL message, usually in
    another channel; it is not a reply and must not anchor reply context."""
    reference = getattr(message, "reference", None)
    return bool(reference) and getattr(getattr(reference, "type", None), "name", "") != "forward"


async def replied_message(message: Any) -> Optional[Any]:
    """The replied-to message: the copy Discord sent along, else one REST fetch, else None."""
    if not is_reply(message):
        return None
    resolved = getattr(message.reference, "resolved", None)
    if resolved is not None:
        return resolved
    with suppress(Exception):  # 404 (deleted), 403 (no history permission), transport: no quote
        return await message.channel.fetch_message(message.reference.message_id)
    return None


async def thread_starter_rows(thread: Any, keep: Callable[..., Optional[str]], *, is_thread: bool,
                              warm: bool, known: set[str]) -> list[tuple[str, str]]:
    """Backfill row for the channel message a thread was opened from, formatted by the caller's ``keep``;
    none once the bot already spoke in the thread, or for a forum post, whose opening message is in the
    thread itself (``known``). A bot's alert counts even where other bots' chatter is left out: it is what
    the user opened the thread about.

    The starter lives in the PARENT channel under the thread's id; the thread's own history holds only a
    system pointer, so without it a thread opened from an alert backfills empty."""
    if not is_thread or warm or str(thread.id) in known:
        return []
    starter = getattr(thread, "starter_message", None)
    if starter is None:
        with suppress(Exception):  # 404 for a standalone thread, 403 without history access
            starter = await thread.parent.fetch_message(thread.id)
    line = keep(starter, starter=True) if starter is not None else None
    return [("", f"(thread starter) {line}")] if line else []
