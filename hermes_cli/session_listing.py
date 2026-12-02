"""Shared session-listing helpers for CLI and gateway slash surfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.i18n import t
from utils import is_truthy_value

_LIST_WORDS = {"list", "ls", "browse"}
_SEARCH_WORDS = {"search", "find"}
SUBAGENT_SOURCE = "subagent"
# Mirrors persistence.sqlite.conversation._store.sessions.RUNNING_SUBAGENTS.
RUNNING_SUBAGENTS = "running"
#: ``sessions.show_subagents`` resolved to a listing mode: hide delegate runs, list only the running
#: ones, list all. The key takes ``false`` | ``"active"`` | ``true`` (booleans as before).
SUBAGENT_SIDEBAR_MODES = ("none", "active", "all")
_SIDEBAR_INCLUDE: dict[str, bool | str] = {"none": False, "active": RUNNING_SUBAGENTS, "all": True}


def resolve_subagent_sidebar_mode(value: Any) -> str:
    """``none`` | ``active`` | ``all`` for one ``sessions.show_subagents`` value.

    ``"active"`` lists only delegate runs still in flight; any other truthy value (``true``,
    ``"yes"``, ``1``) keeps meaning every run, and everything else (``false``, unset, unknown
    strings) hides them, so boolean configs read exactly as before.
    """
    if isinstance(value, str) and value.strip().lower() == "active":
        return "active"
    return "all" if is_truthy_value(value) else "none"


def subagent_sidebar_mode(hermes_home: str | Path) -> str:
    """``sessions.show_subagents`` mode from *hermes_home*'s own config.yaml. One ``serve`` lists
    many profiles' stores, so the store's home decides, never the process ``HERMES_HOME``.
    ``none`` when the config cannot be read (the listing keeps its default shape)."""
    from hermes_cli.config import load_config_readonly
    from hermes_scope import push_state

    try:
        with push_state(home=str(hermes_home)):
            sessions_cfg = load_config_readonly().get("sessions")
    except (OSError, ValueError):
        return "none"
    return resolve_subagent_sidebar_mode(sessions_cfg.get("show_subagents") if isinstance(sessions_cfg, dict) else None)


def show_subagent_sessions(hermes_home: str | Path) -> bool:
    """True when *hermes_home* lists every delegate run (``sessions.show_subagents: true``)."""
    return subagent_sidebar_mode(hermes_home) == "all"


def subagent_include_marker(hermes_home: str | Path) -> bool | str:
    """The store's ``include_subagents`` value for *hermes_home*: ``False`` (none), ``"running"``
    (active: only delegate runs still in flight) or ``True`` (all)."""
    return _SIDEBAR_INCLUDE[subagent_sidebar_mode(hermes_home)]


def subagent_listing_scope(
    hermes_home: str | Path, *, source: str | None = None, sources: list[str] | None = None,
    exclude_sources: list[str] | None = None,
) -> tuple[bool | str, list[str] | None]:
    """``(include_subagents, exclude_sources)`` for one human-facing session list (#97202).

    With ``sessions.show_subagents`` at ``"active"`` or ``true``, delegate runs join a list that
    is not scoped to named sources and either has no exclusions or excludes the ``subagent`` source
    itself (the desktop recents shape); that exclusion is dropped so the runs actually land
    (``"active"`` keeps only the running ones, see ``RUNNING_SUBAGENTS``). A slice that excludes
    other sources without ``subagent`` (the per-platform messaging lists) keeps its shape.
    """
    excluded = list(exclude_sources or [])
    if source or sources or (excluded and SUBAGENT_SOURCE not in excluded):
        return False, exclude_sources
    include = subagent_include_marker(hermes_home)
    if not include:
        return False, exclude_sources
    return include, [s for s in excluded if s != SUBAGENT_SOURCE] or None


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
    if persistence is not None:
        from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
        scoped = None if include_all_sources else source
        entries = persistence.sessions.list_sessions(SessionQuery(
            sources=(scoped,) if scoped else None,
            session_key=session_key,
            exclude_sources=tuple(exclude_sources or ()),
            search_text=search or None,
            order=SessionOrder.LAST_ACTIVE if search or order_by_last_active else SessionOrder.STARTED_AT,
        ), SessionWindow(limit=max(limit * 4, limit)))
        rows = [entry.as_list_row() for entry in entries]
    else:
        rows = session_db.list_sessions_rich(
            source=None if include_all_sources else source,
            session_key=session_key,
            exclude_sources=exclude_sources,
            limit=max(limit * 4, limit),
            search_query=search or None,
            order_by_last_active=bool(search) or order_by_last_active,
        )
    result: list[dict[str, Any]] = []
    for row in rows:
        is_current = bool(current_session_id and row.get("id") == current_session_id)
        if (is_current and not include_current_session) or (
            not include_unnamed and not row.get("title") and not search and not is_current
        ):
            continue
        result.append({**row, "is_current_session": True} if is_current else row)
        if len(result) >= limit:
            break
    return result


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
    which numbers cannot re-run) offers titles and ids only. The current session is listed
    unnumbered. ``notice`` adds an explanatory line above the footer — e.g. when a requested scope widening
    (``all``) was declined, so the caller isn't left guessing why sessions are missing.
    """
    if not rows:
        return "\n".join([t("gateway.sessions.listing_empty"), *([notice] if notice else [])])
    lines = [f"📋 **{title}**", ""]
    numbered = 0
    for row in rows:
        current = bool(row.get("is_current_session"))
        numbered += not current
        marker = "•" if current else f"{numbered}."
        current_part = f" {t('gateway.sessions.listing_current')}" if current else ""
        preview = str(row.get("preview") or "")[:40]
        source = str(row.get("source") or "")
        source_part = f" `{source}`" if include_source and source else ""
        preview_part = f" — _{preview}_" if preview else ""
        lines.append(
            f"{marker} **{row.get('title') or '—'}**{current_part}{source_part}"
            f" — `{row.get('id') or ''}`{preview_part}"
        )
    return "\n".join([
        *lines, "", *([notice] if notice else []),
        t("gateway.sessions.listing_footer_pick", command=resume_command) if resume_command
        else t("gateway.sessions.listing_footer_ids"),
        t("gateway.sessions.listing_footer_more"),
    ])
