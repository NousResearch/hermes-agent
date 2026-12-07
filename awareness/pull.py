"""One pull-watcher tick for one watched account, at zero model tokens.

Reads go through ``connector_read`` (the same read-only gate as ``hermes connectors call``), the
code filter decides what is queued, and ``queue.commit_tick`` stores the items and THEN the new
cursor in one transaction, so a failed tick never skips changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional

from awareness.consent import WatchAccount
from awareness.filters import FILTERS, TickContext
from awareness.queue import Change, commit_tick, prune, read_cursor, record_event
from awareness.watchers import DEFINITIONS, Call, CursorFrom, WatcherDefinition, path_get, path_values
from hermes_time import now as _hermes_now
from tools.connectors.reads import ConnectorReadError, Failure, ReadRequest, connector_read

__all__ = ["TickResult", "WatcherBroken", "run_watch_tick"]

logger = logging.getLogger(__name__)

_MAX_PAGES = 5
_MAX_DETAILS = 50


class WatcherBroken(Exception):
    """The tick could not read the account; ``failure`` keeps the read's class (sign-in vs other)."""

    def __init__(self, failure: Failure, message: str) -> None:
        super().__init__(message)
        self.failure = failure


@dataclass(frozen=True)
class TickResult:
    app: str
    seen: int
    queued: int
    filtered: int
    cursor: Optional[str]


@dataclass(frozen=True)
class _Reader:
    account: WatchAccount
    app: str

    def read(self, call: Call, values: Mapping[str, Optional[str]], extra: Optional[Mapping[str, Any]] = None) -> Any:
        mcp = self.account.mcp_server is not None
        request = ReadRequest(app=self.account.mcp_server if mcp else self.app, tool=call.tool,
                              arguments={**_fill(call.args, values), **(extra or {})},
                              account=self.account.account, mcp=mcp)
        try:
            return connector_read(request, connect_mcp=True).get("response")
        except ConnectorReadError as exc:
            raise WatcherBroken(exc.failure, str(exc)) from exc


def _fill(args: Mapping[str, Any], values: Mapping[str, Optional[str]]) -> dict[str, Any]:
    filled: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
            value = values.get(value[1:-1])
            if value is None:
                continue
        filled[key] = value
    return filled


def _definition_for(account: WatchAccount) -> WatcherDefinition:
    if account.app is not None:
        definition = DEFINITIONS.get(account.app)
        if definition is None:
            raise WatcherBroken(Failure.refused, f"Hermes has no watcher for {account.app} yet.")
        return definition
    return _mcp_definition(str(account.mcp_server))


def _mcp_definition(server: str) -> WatcherDefinition:
    """The definition whose feed tool this MCP server exposes (connecting the server first)."""
    from tools.mcp import manager as mcp_manager
    from tools.mcp.schema import mcp_prefixed_tool_name
    from tools.registry import registry

    status = next((row for row in mcp_manager.get_mcp_status() if row.get("name") == server), None)
    if status is None:
        raise WatcherBroken(Failure.refused, f"This profile has no MCP server called {server!r}.")
    if status.get("status") not in ("connected", "lazy"):
        mcp_manager.discover_mcp_tools(allowed_mcp_names=[server])
    for definition in DEFINITIONS.values():
        if registry.get_entry(mcp_prefixed_tool_name(server, definition.feed.tool)) is not None:
            return definition
    feeds = ", ".join(d.feed.tool for d in DEFINITIONS.values())
    raise WatcherBroken(Failure.refused, f"MCP server {server!r} has none of the change-feed tools "
                                         f"Hermes watches ({feeds}).")


def _fetch(reader: _Reader, call: Call, items_path: tuple, definition: WatcherDefinition,
           values: Mapping[str, Optional[str]]) -> tuple[list[Mapping[str, Any]], Any]:
    """All pages of one listing call: (items, last response)."""
    items: list[Mapping[str, Any]] = []
    page: Optional[str] = None
    response: Any = None
    for _ in range(_MAX_PAGES):
        extra = {definition.page_arg: page} if page and definition.page_arg else None
        response = reader.read(call, values, extra)
        items.extend(item for item in path_values(response, items_path) if isinstance(item, Mapping))
        page = path_get(response, definition.next_page) if definition.next_page else None
        if not page:
            break
    return items, response


def _item_id(definition: WatcherDefinition, item: Mapping[str, Any]) -> Optional[str]:
    parts = []
    for candidates in definition.item_id:
        part = next((v for v in (path_get(item, path) for path in candidates) if v not in (None, "")), None)
        if part is None:
            return None
        parts.append(str(part))
    return ":".join(parts)


def _summary(definition: WatcherDefinition, item: Mapping[str, Any]) -> dict[str, str]:
    """Short string fields only: a summary is for triage, never a copy of the item."""
    summary: dict[str, str] = {}
    for name, candidates in definition.summary.items():
        value = next((v for v in (path_get(item, path) for path in candidates) if v not in (None, "", [])), None)
        if value is not None:
            summary[name] = (",".join(map(str, value)) if isinstance(value, list) else str(value))[:200]
    return summary


def _with_details(reader: _Reader, definition: WatcherDefinition, items: list[Mapping[str, Any]],
                  values: Mapping[str, Optional[str]]) -> list[Mapping[str, Any]]:
    if definition.detail is None:
        return items
    detailed: list[Mapping[str, Any]] = []
    for item in items[:_MAX_DETAILS]:
        item_id = _item_id(definition, item)
        if definition.detail_unless in item or item_id is None:
            detailed.append(item)
            continue
        response = reader.read(definition.detail, {**values, "id": item_id})
        body = path_get(response, ())
        detailed.append({**item, **body} if isinstance(body, Mapping) else item)
    return detailed


def _next_cursor(definition: WatcherDefinition, response: Any, items: list[Mapping[str, Any]],
                 cursor: Optional[str], tick_start: str) -> Optional[str]:
    if definition.cursor_from is CursorFrom.tick_start:
        return tick_start
    if definition.cursor_from is CursorFrom.response:
        found = path_get(response, definition.cursor_path)
        return str(found) if found not in (None, "") else cursor
    stamps = [str(path_get(item, definition.cursor_path) or "") for item in items]
    stamps = [s for s in stamps if s] + ([cursor] if cursor else [])
    return max(stamps, key=_as_number) if stamps else None


def _as_number(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return 0.0


def run_watch_tick(account: WatchAccount, *, now: Optional[datetime] = None) -> TickResult:
    """Read the account's changes since its cursor, filter them, queue them, advance the cursor."""
    definition = _definition_for(account)
    reader = _Reader(account=account, app=definition.app)
    started = now or _hermes_now()
    tick_start = started.isoformat(timespec="seconds")
    cursor = read_cursor(account.key)
    values: dict[str, Optional[str]] = {
        "cursor": cursor, "now": tick_start,
        "horizon": (started + timedelta(days=definition.window_days)).isoformat(timespec="seconds"),
    }
    start_response: Any = None
    if cursor is None and definition.start_cursor is not None:
        start_response = reader.read(definition.start_cursor, values)
    if cursor is None and definition.bootstrap is not None:
        items, response = _fetch(reader, definition.bootstrap, definition.bootstrap_items, definition, values)
    else:
        items, response = _fetch(reader, definition.feed, definition.items, definition, values)
    items = _with_details(reader, definition, items, values)
    rule = FILTERS[definition.app]
    ctx = TickContext(now=started, window_days=definition.window_days, cursor=cursor)
    changes: dict[str, Change] = {}
    for item in items:
        item_id = _item_id(definition, item)
        kind = rule(item, ctx) if item_id else None
        if item_id and kind:
            changes[item_id] = Change(app=definition.app, item_id=item_id, kind=kind,
                                      summary=_summary(definition, item))
    if start_response is not None:
        found = path_get(start_response, definition.start_cursor_path)
        new_cursor = str(found) if found not in (None, "") else None
    else:
        new_cursor = _next_cursor(definition, response, items, cursor, tick_start)
    queued = commit_tick(account.key, list(changes.values()), new_cursor)
    record_event("tick", account=account.key, items=len(items), filtered=len(items) - len(changes))
    prune(tick_start)
    logger.info("Watcher %s: %d seen, %d new, %d filtered, cursor %s", account.key, len(items), queued,
                len(items) - len(changes), new_cursor)
    return TickResult(app=definition.app, seen=len(items), queued=queued,
                      filtered=len(items) - len(changes), cursor=new_cursor)
