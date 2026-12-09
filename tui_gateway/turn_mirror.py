"""Mirror locally-served turns of gateway-owned sessions back to their platform chat.

A session whose state.db ``source`` resolves to a gateway platform (``telegram``, ``discord``,
...) belongs to the messaging gateway.  When such a session is continued from a local surface —
the Desktop chat, the TUI, the dashboard — the exchange exists only on that surface; the
platform's own chat never sees it, so the user's record on the platform is incomplete.

With ``display.platforms.<platform>.mirror_local_turns`` enabled, each completed local turn is
forwarded to the session's own chat (the ``chat_id``/``thread_id`` the gateway stored on the
session row) through the platform plugin's standalone sender — the same ``hermes send`` /
cron-delivery helper chain, so no live gateway connection is required:

    📲

    > the user's message, quoted line by line

    the assistant's reply

Only complete exchanges are mirrored; nothing is sent for synthetic turns (compaction markers,
auto-continue, background notices), silent responses, or empty replies.  Delivery is persisted in
:mod:`tui_gateway.turn_mirror_outbox` and drained in order per chat, so a quit, a transient network
failure, or a platform rate limit does not silently leave a hole in the record.  A mirror must
never delay, break, or alter the turn it mirrors.

Group/channel sessions are **not** mirrored by default: quoting a locally typed message into a
group would show it to every member.  Set ``mirror_local_turns_allow_groups: true`` to opt in.

Config (resolved like every display setting: ``display.platforms.<platform>.<key>`` wins, the
top-level ``display.<key>`` is the fallback; defaults in parentheses):

    mirror_local_turns: false          # master switch (false)
    mirror_local_turns_silent: true    # ``disable_notification`` on the mirrored sends (true)
    mirror_local_turns_4096_split: false
                                       # false: keep one message where possible; a longer
                                       #   payload paginates past the platform cap
                                       # true: split into standalone <=4096 messages
    mirror_local_turns_label: "📲"     # first-line marker; "" hides it
    mirror_local_turns_timestamp: false  # append the local completion time to the marker (false)
    mirror_local_turns_allow_groups: false  # mirror group/channel sessions too (false)
    mirror_local_turns_attachments: true    # upload user images and reply ``MEDIA:`` files (true)
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

# The silent-response filter token: a reply that is only this token means "nothing was said".
_SILENT_REPLY = "[SILENT]"
# Local file markers the Desktop renderer intercepts; a plain-text platform has no channel for
# them, so they become attachments (or are stripped when attachments are off).
_MEDIA_RE = re.compile(r"MEDIA:(\S+)")
_MAX_ATTACHMENTS = 10


@dataclass(frozen=True)
class MirrorPlan:
    """One resolved mirror delivery: where, what, and how."""

    platform: str
    chat_id: str
    message: str
    thread_id: Optional[str] = None
    silent: bool = True
    chunk_indicators: bool = True  # False in the "split into standalone messages" mode
    media_files: tuple[tuple[str, bool], ...] = ()
    dedupe_key: str = ""


def quote_block(text: str) -> str:
    """Blockquote of *text*: every line gets a ``> `` prefix; blank lines keep the quote open."""
    lines = str(text).rstrip().splitlines()
    return "\n".join(f"> {line}" if line.strip() else ">" for line in lines)


def _strip_media(text: str) -> tuple[str, list[str]]:
    """Remove ``MEDIA:`` markers from *text* and return the local paths they referenced."""
    paths = [match.group(1) for match in _MEDIA_RE.finditer(text)]
    cleaned = _MEDIA_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip(), paths


def compose_mirror_message(user_text: str, reply_text: str, label: str = "",
                           timestamp: str = "") -> str:
    """The mirrored copy: optional marker line, the quoted user message, then the reply."""
    header = " ".join(part for part in (str(label).strip(), str(timestamp).strip()) if part)
    parts = [header] if header else []
    parts.append(quote_block(user_text))
    parts.append(str(reply_text).rstrip())
    return "\n\n".join(parts)


def mirror_settings(cfg: dict, platform: str) -> Optional[dict]:
    """Resolved settings when mirroring is enabled for *platform*, else None."""
    from gateway.display_config import resolve_display_setting

    if not resolve_display_setting(cfg, platform, "mirror_local_turns", False):
        return None
    return {
        "silent": bool(resolve_display_setting(cfg, platform, "mirror_local_turns_silent", True)),
        "chunk_indicators": not bool(
            resolve_display_setting(cfg, platform, "mirror_local_turns_4096_split", False)),
        "label": str(resolve_display_setting(cfg, platform, "mirror_local_turns_label", "📲") or ""),
        "timestamp": bool(resolve_display_setting(cfg, platform, "mirror_local_turns_timestamp", False)),
        "allow_groups": bool(
            resolve_display_setting(cfg, platform, "mirror_local_turns_allow_groups", False)),
        "attachments": bool(
            resolve_display_setting(cfg, platform, "mirror_local_turns_attachments", True)),
    }


def _dedupe_key(session_id: str, rid: str, platform: str, chat_id: str,
                user_text: str, reply: str) -> str:
    if session_id and rid:
        return f"{session_id}:{rid}"
    digest = hashlib.sha256(
        "\x00".join((platform, chat_id, user_text, reply)).encode("utf-8", "replace")
    ).hexdigest()
    return f"anon:{digest}"


def build_mirror_plan(*, platform: str, chat_id: str, thread_id: Optional[str],
                      user_text: Any, reply_text: Any, display_kind: Optional[str],
                      rid: str, cfg: dict, chat_type: Optional[str] = None,
                      images: Optional[list[str]] = None,
                      session_id: str = "") -> Optional[MirrorPlan]:
    """The one decision point; returns what to send, or None. No I/O — pure and testable."""
    if display_kind or str(rid).startswith("__"):
        return None  # synthetic turn: compaction marker, auto-continue, relay, ...
    reply = reply_text if isinstance(reply_text, str) else ""
    reply, reply_media = _strip_media(reply)
    images = [str(p) for p in (images or []) if str(p).strip()]
    if not isinstance(user_text, str):
        user_text = ""
    if not user_text.strip() and not images:
        return None
    if not reply.strip() and not reply_media:
        return None
    if reply.strip() == _SILENT_REPLY:
        return None
    if not platform or not chat_id:
        return None
    settings = mirror_settings(cfg, platform)
    if settings is None:
        return None
    effective_type = str(chat_type or "").strip().lower()
    if not effective_type and str(chat_id).startswith("-"):
        effective_type = "group"  # legacy row without chat_type: a negative id is a Telegram group
    if effective_type != "dm" and not settings["allow_groups"]:
        return None  # unknown/group/channel: never expose a local message without an explicit opt-in
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M") if settings["timestamp"] else ""
    attachments: list[tuple[str, bool]] = []
    if settings["attachments"]:
        seen: set[str] = set()
        for path in images + reply_media:
            if path in seen:
                continue
            seen.add(path)
            if os.path.isfile(path):
                attachments.append((path, False))
            else:
                logger.debug("mirror attachment missing, skipped: %s", path)
    quoted = user_text if user_text.strip() else "[image]"
    shown_reply = reply if reply.strip() else "[file]"
    return MirrorPlan(
        platform=platform,
        chat_id=str(chat_id),
        thread_id=thread_id or None,
        message=compose_mirror_message(quoted, shown_reply, settings["label"], timestamp),
        silent=settings["silent"],
        chunk_indicators=settings["chunk_indicators"],
        media_files=tuple(attachments[:_MAX_ATTACHMENTS]),
        dedupe_key=_dedupe_key(session_id, rid, platform, str(chat_id), quoted, shown_reply),
    )


def resolve_mirror_target(session: dict, agent: Any) -> tuple[str, str, Optional[str], str]:
    """``(platform, chat_id, thread_id, chat_type)`` for the session's own chat, or empty values.

    Reads the gateway-stored ``source``/``chat_id``/``thread_id``/``chat_type`` off the session
    row — the same facts the gateway itself would deliver to.  Fail-closed: any missing piece skips
    the mirror rather than guessing a target.
    """
    session_id = str(getattr(agent, "session_id", "") or "").strip() or str(session.get("session_key") or "").strip()
    if not session_id:
        return "", "", None, ""
    row: dict = {}
    try:
        from tui_gateway.session_workdir import _session_db

        with _session_db(session) as db:
            getter = getattr(db, "get_session", None) if db is not None else None
            fetched = getter(session_id) if callable(getter) else None
            row = fetched if isinstance(fetched, dict) else {}
    except Exception:
        logger.debug("mirror target lookup failed", exc_info=True)
        return "", "", None, ""
    platform = str(row.get("source") or "").strip().lower()
    chat_id = str(row.get("chat_id") or "").strip()
    thread_id = str(row.get("thread_id") or "").strip() or None
    chat_type = str(row.get("chat_type") or "").strip().lower()
    return platform, chat_id, thread_id, chat_type


def _session_id(session: dict, agent: Any) -> str:
    return (str(getattr(agent, "session_id", "") or "").strip()
            or str(session.get("session_key") or "").strip())


def mirror_turn(session: dict, agent: Any, user_text: Any, reply_text: Any, *,
                display_kind: Optional[str] = None, rid: str = "",
                images: Optional[list[str]] = None) -> None:
    """Entry point: decide, then persist one completed local turn for ordered delivery.

    Never raises and never blocks the caller (the turn's own worker thread).
    """
    try:
        from tui_gateway import turn_mirror_outbox

        turn_mirror_outbox.resume_pending()
        platform, chat_id, thread_id, chat_type = resolve_mirror_target(session, agent)
        if not platform:
            return
        from tui_gateway.session_lifecycle import _is_gateway_owned_source

        if not _is_gateway_owned_source(platform):
            return
        from tui_gateway.server import _load_cfg

        plan = build_mirror_plan(
            platform=platform, chat_id=chat_id, thread_id=thread_id, chat_type=chat_type,
            user_text=user_text, reply_text=reply_text, display_kind=display_kind, rid=rid,
            cfg=_load_cfg(), images=images, session_id=_session_id(session, agent),
        )
        if plan is None:
            return
        turn_mirror_outbox.enqueue(plan, plan.dedupe_key)
    except Exception:
        logger.debug("mirror decision failed", exc_info=True)
