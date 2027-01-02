"""Shared session-listing helpers for CLI and gateway slash surfaces."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from agent.i18n import t
from utils import is_truthy_value

_LIST_WORDS = {"list", "ls", "browse"}
_SEARCH_WORDS = {"search", "find"}
SUBAGENT_SOURCE = "subagent"


def show_subagent_sessions(hermes_home: str | Path) -> bool:
    """``sessions.show_subagents`` from *hermes_home*'s own config.yaml. One ``serve`` lists many
    profiles' stores, so the store's home decides, never the process ``HERMES_HOME``. False when
    the config cannot be read (the listing keeps its default shape)."""
    from hermes_cli.config import load_config_readonly
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(hermes_home))
    try:
        sessions_cfg = load_config_readonly().get("sessions") or {}
    except Exception:
        return False
    finally:
        reset_hermes_home_override(token)
    return isinstance(sessions_cfg, dict) and is_truthy_value(sessions_cfg.get("show_subagents"))


def subagent_listing_scope(
    hermes_home: str | Path, *, source: str | None = None, sources: list[str] | None = None,
    exclude_sources: list[str] | None = None,
) -> tuple[bool, list[str] | None]:
    """``(include_subagents, exclude_sources)`` for one human-facing session list (#97202).

    With ``sessions.show_subagents`` on, delegate runs join a list that is not scoped to named
    sources and either has no exclusions or excludes the ``subagent`` source itself (the desktop
    recents shape); that exclusion is dropped so the runs actually land. A slice that excludes
    other sources without ``subagent`` (the per-platform messaging lists) keeps its shape.
    """
    excluded = list(exclude_sources or [])
    if source or sources or (excluded and SUBAGENT_SOURCE not in excluded):
        return False, exclude_sources
    if not show_subagent_sessions(hermes_home):
        return False, exclude_sources
    return True, [s for s in excluded if s != SUBAGENT_SOURCE] or None


def hide_internal_sources(exclude_sources: list[str] | None, *, chosen: bool) -> list[str]:
    """``exclude_sources`` plus the worker sources a conversation list leaves out (#172287). One-shot runs
    are dropped row by row instead (``SessionQuery.exclude_oneshot_runs``): a person can make a chat of one.

    ``chosen``: the request sent its own exclusions. Kanban workers are then its call, because the
    mobile apps list them behind their "Kanban workers" filter; tool runs stay out.
    """
    return [*(exclude_sources or []), "tool", *([] if chosen else ["kanban"])]


def parse_session_listing_parts(parts: list[str]) -> tuple[bool, bool, str, str | None]:
    """Parse `/resume` words into ``(include_all_sources, include_unnamed, target, search_query)``.

    ``all`` widens source scope, ``full`` keeps unnamed sessions, ``search``/``find`` makes the rest
    a query (``None`` = not requested, ``""`` = requested with no terms). Flags are honored only
    before the first positional word so titles containing "all" aren't misparsed; anything else is
    the target (a number from the listing, a session id or a title).
    """
    flags = {"all": False, "full": False}
    target_parts: list[str] = []
    for i, part in enumerate(parts):
        lower = part.strip().lower()
        if not target_parts:
            if lower in _LIST_WORDS:
                continue
            if lower in {"all", "--all", "full", "--full"}:
                flags[lower.lstrip("-")] = True
                continue
            if lower in _SEARCH_WORDS:
                return flags["all"], flags["full"], "", " ".join(parts[i + 1:]).strip()
        target_parts.append(part)
    return flags["all"], flags["full"], " ".join(target_parts).strip(), None


def query_session_listing(
    session_db: Any,
    *,
    source: str | None,
    session_key: str | None = None,
    current_session_id: str | None = None,
    include_current_session: bool = False,
    include_all_sources: bool = False,
    include_unnamed: bool = False,
    search_query: str | None = None,
    limit: int = 10,
    exclude_sources: list[str] | None = None,
    persistence: Any = None,
    order_by_last_active: bool = False,
) -> list[dict[str, Any]]:
    """Return session rows for interactive listing surfaces (shared CLI/gateway policy).

    Source-scoped unless global is requested; unnamed hidden unless a full listing is asked for;
    current session hidden unless requested (then marked ``is_current_session``); ``session_key``
    restricts gateway callers to one lane before the DB limit applies. With ``search_query`` rows
    are filtered by title/id in SQL, ordered by recent activity, and unnamed sessions stay visible
    since an id match may be the only handle; ``order_by_last_active`` ranks a browse by lineage
    activity too (the messaging picker, #114271). Rows are read through ``persistence`` (a storage
    interface handle) when given, else through ``session_db``.
    """
    search = (search_query or "").strip()
    result: list[dict[str, Any]] = []
    page_size, offset = max(limit * 4, 1), 0
    while len(result) < limit:
        rows = _session_listing_page(
            session_db, persistence=persistence, source=None if include_all_sources else source,
            session_key=session_key, exclude_sources=exclude_sources, search=search,
            order_by_last_active=bool(search) or order_by_last_active, limit=page_size, offset=offset)
        offset += len(rows)
        for row in rows:
            is_current = bool(current_session_id and row.get("id") == current_session_id)
            if (is_current and not include_current_session) or (
                not include_unnamed and not row.get("title") and not search and not is_current
            ):
                continue
            result.append({**row, "is_current_session": True} if is_current else row)
            if len(result) >= limit:
                break
        if len(rows) < page_size:
            break
    return result


def _session_listing_page(session_db, *, persistence, source, session_key, exclude_sources,
                          search, order_by_last_active, limit, offset) -> list[dict[str, Any]]:
    """One raw page, with the offset applied before display filters."""
    if persistence is not None:
        from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
        entries = persistence.sessions.list_sessions(SessionQuery(
            sources=(source,) if source else None, session_key=session_key,
            exclude_sources=tuple(exclude_sources or ()), search_text=search or None,
            order=SessionOrder.LAST_ACTIVE if order_by_last_active else SessionOrder.STARTED_AT,
        ), SessionWindow(limit=limit, offset=offset))
        return [entry.as_list_row() for entry in entries]
    return session_db.list_sessions_rich(
        source=source, session_key=session_key, exclude_sources=exclude_sources,
        limit=limit, offset=offset, search_query=search or None, order_by_last_active=order_by_last_active)


# Adapters parse different markup dialects and may derive mentions from raw
# text. Replace syntax in data rather than relying on Markdown escapes.
_LISTING_PUNCTUATION = str.maketrans({
    "@": "ⓐ", "<": "‹", ">": "›", "&": "⅋", "`": "′", "*": "∗", "_": "‐",
    "~": "∼", "|": "∣", "[": "⟦", "]": "⟧", "\\": "∖", "/": "∕", ":": "∶",
    ".": "·", "。": "·", "$": "＄", "{": "❴", "}": "❵",
})


def _listing_text(value: object, *, code: bool = False) -> str:
    """One inert gateway fragment, including any room label appended to a title."""
    text = str(value or "")
    if code and re.fullmatch(r"[a-zA-Z0-9_-]+", text):
        return text  # Keep ordinary session IDs and source names copyable.
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    # Keep numeric continuation suffixes such as "Plan #2".
    text = re.sub(r"#(?![0-9]+\Z)", "♯", " ".join(text.split()))
    return text.translate(_LISTING_PUNCTUATION)


def _listing_usage(resume_command: str | None, *, display_labels: bool) -> str:
    if display_labels:
        # Sanitized titles and Matrix room labels are not lookup keys.
        pick = f"`{resume_command} 1` · " if resume_command else ""
        return t("cli.commands.shared.usage", usage=f"{pick}`/resume <{t('cli.session.column_id')}>`")
    if resume_command:
        return t("gateway.sessions.listing_footer_pick", command=resume_command)
    return t("gateway.sessions.listing_footer_ids")


def format_gateway_session_listing(
    rows: list[dict[str, Any]],
    *,
    include_source: bool = False,
    title: str = "Sessions",
    notice: str | None = None,
    resume_command: str | None = "/resume",
) -> str:
    """Render a compact Markdown-ish session list for gateway messengers.

    Rows other than the current session are numbered in order and ``resume_command`` (``/resume``
    with the listing's ``all``/``full`` words) plus a number picks that row; ``None`` (a search,
    which numbers cannot re-run) offers IDs and any unchanged titles. The current session is listed
    unnumbered. ``notice`` adds an explanatory line above the footer — e.g. when a requested scope widening
    (``all``) was declined, so the caller isn't left guessing why sessions are missing.
    """
    if not rows:
        return "\n".join([t("gateway.sessions.listing_empty"), *([notice] if notice else [])])
    lines = [f"📋 **{_listing_text(title)}**", ""]
    numbered = 0
    display_labels = False
    for row in rows:
        current = bool(row.get("is_current_session"))
        numbered += not current
        marker = "•" if current else f"{numbered}."
        current_part = f" {t('gateway.sessions.listing_current')}" if current else ""
        raw_title = row.get("title") or ""
        label = _listing_text(raw_title)
        if label != raw_title or (include_source and row.get("source") == "matrix"):
            display_labels = True
        preview = _listing_text(str(row.get("preview") or "")[:40])[:40]
        source = _listing_text(row.get("source"), code=True)
        session_id = _listing_text(row.get("id"), code=True)
        source_part = f" `{source}`" if include_source and source else ""
        preview_part = f" — _{preview}_" if preview else ""
        lines.append(
            f"{marker} **{label or '—'}**{current_part}{source_part}"
            f" — `{session_id}`{preview_part}"
        )
    return "\n".join([
        *lines, "", *([notice] if notice else []),
        _listing_usage(resume_command, display_labels=display_labels),
        t("gateway.sessions.listing_footer_more"),
    ])
