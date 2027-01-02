from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from tools.connectors.gateway import bridge
from tools.connectors.gateway.bridge import NOT_SET_UP, NOT_SET_UP_MESSAGE, SIGN_IN_EXPIRED, UNREACHABLE
from tools.connectors.gateway.client import agent_off
from tools.connectors.gateway.names import format_connector_name, is_connector_name, vendor_slug_candidates
from tools.tool_search_catalog import CatalogEntry, Service, _fn

logger = logging.getLogger(__name__)

# Match JavaScript trim(): Python's default strip also removes U+0085 and U+001C–U+001F, but keeps U+FEFF.
_QUERY_TRIM = (
    " \t\n\v\f\r\u00a0\u1680\u2000\u2001\u2002\u2003\u2004"
    "\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)


def connections_in_scope(tool_defs: Iterable[dict[str, Any]]) -> bool:
    return any(_fn(td).get("name") == "manage_connections" for td in tool_defs)


def connectors_unavailable(failure: str, *, verb: str,
                           names: Optional[list[str]] = None) -> dict[str, Any]:
    if failure == NOT_SET_UP:
        from tools.connectors.gateway.config import guest_setup_failure

        hint = (f"{NOT_SET_UP_MESSAGE} Hosted apps (Gmail, Calendar, Notion and more) are then searchable. "
                "If the request is better served by the tools above, use those instead.")
        if last_failure := guest_setup_failure():
            hint += f" The last attempt failed, so tell the user before retrying: {last_failure}"
        field: dict[str, Any] = {"status": NOT_SET_UP, "hint": hint}
        if names:
            field["names"] = names
        return field
    hint = (f"Hosted connector tools could not be {verb} right now. "
            "Do not conclude the app is missing.")
    if failure == SIGN_IN_EXPIRED:
        hint += " The user must sign in to Nous again."
    field = {"status": "unavailable", "reason": failure, "hint": hint}
    if names:
        field["names"] = names
    return field


def _connector_entry(name: str, connector: str, schema: dict[str, Any]) -> CatalogEntry:
    description = str(schema.get("description") or "")
    from tools.connectors.gateway.files import model_parameters

    parameters = model_parameters(name, schema.get("input_schema"), schema.get("file_downloadable"),
                                  requires_context=schema.get("requires_context"))
    tool_def = {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}
    return CatalogEntry(name=name, description=description, schema=tool_def,
                        source="connectors", source_name=connector,
                        semantic=schema.get("source") != "native",
                        display_name=schema.get("display_name") or schema.get("displayName") or "",
                        search_hint=schema.get("search_hint") or schema.get("searchHint") or "")


@dataclass
class ConnectorGroup:
    entries: list[CatalogEntry] = field(default_factory=list)
    services: set[Service] = field(default_factory=set)
    degraded: tuple[str, ...] = ()


def _services(hits: dict[str, Any]) -> set[Service]:
    disabled = agent_off()
    known = hits.get("known_connectors") or hits.get("knownConnectors") or []
    services = set()
    for row in [*known, *(hits.get("connections") or [])]:
        if isinstance(row, str):
            if row.lower() not in disabled:
                services.add(Service(row.lower()))
            continue
        name = row["connector"].lower()
        if name not in disabled:
            services.add(Service(name, row.get("display_name") or row.get("displayName") or "", row.get("connected")))
    return services


def _entries(slugs: list[str], schemas: dict[str, Any]) -> tuple[list[CatalogEntry], bool]:
    """The callable tools, and whether every slug came with its own definition."""
    picked: dict[str, tuple[str, CatalogEntry]] = {}
    complete = True
    for slug in slugs:
        schema = schemas.get(slug)
        if not isinstance(schema, dict) or not schema.get("connector"):
            complete = False
            continue
        connector = schema["connector"].lower()
        name = format_connector_name(connector, slug)
        # A definition may name its tool with or without the app prefix; both compose to one callable name.
        if format_connector_name(connector, schema.get("tool", slug)) != name:
            complete = False
            continue
        prior = picked.get(name)
        if prior is not None:
            reaches = vendor_slug_candidates(connector, name.split("__", 2)[2])[0]
            if prior[0] != slug:
                logger.warning("connector %s: vendor slugs %s and %s both compose to %s, which reaches %s",
                               connector, prior[0], slug, name, reaches)
            if prior[0] == slug or slug != reaches:
                continue
        picked[name] = (slug, _connector_entry(name, connector, schema))
    return [entry for _, entry in picked.values()], complete


def _answers(group: Any, query: str) -> Optional[bool]:
    """Whether *group* echoes *query*, or None when it echoes nothing."""
    if not isinstance(group, dict):
        return False
    echo = group.get("use_case")
    return None if echo is None else echo.strip(_QUERY_TRIM) == query.strip(_QUERY_TRIM)


def search_connectors(queries: list[str], connector_search: Optional[Any] = None,
                      call: Optional[Any] = None) -> tuple[list[ConnectorGroup], Optional[str]]:
    empty = [ConnectorGroup() for _ in queries]
    try:
        if connector_search is None:
            connector_search = functools.partial(bridge.connector_search_hits, call=call)
        leg = connector_search([{"use_case": q} for q in queries])
        if leg.failure:
            return empty, leg.failure
        if not leg.payload:
            return empty, None
        hits = leg.payload
        services = _services(hits)
        failures = tuple(name for name, src in hits.get("sources", {}).items() if src["status"] != "ok")
        groups = [ConnectorGroup(degraded=("connectors",)) for _ in queries]
        answers = [_answers(group, query) for group, query in zip(hits["results"], queries)]
        # A group that echoes nothing is known only by position: every query needs a group, none echoing another query.
        positional = len(hits["results"]) == len(queries) and False not in answers
        for i, answered in enumerate(answers):
            if not (positional if answered is None else answered):
                continue
            group = hits["results"][i]
            slugs = group.get("tools")
            entries, complete = _entries(slugs or [], hits["schemas"])
            degraded = failures or (("composio",) if group.get("error") else ())
            if slugs is None or not complete:
                degraded += ("connectors",)
            groups[i] = ConnectorGroup(entries, services, degraded)
        return groups, None
    except Exception:
        logger.warning("connector search merge failed (D32)", exc_info=True)
        return empty, UNREACHABLE


def connector_entries_by_group(queries: list[str], connector_search: Optional[Any] = None,
                               call: Optional[Any] = None) -> tuple[list[list[CatalogEntry]], Optional[str]]:
    groups, failure = search_connectors(queries, connector_search, call)
    return [group.entries for group in groups], failure


def remote_schemas_for(
    names: list[str],
    current_tool_defs: list[dict[str, Any]],
    connector_describe: Optional[Any] = None,
    call: Optional[Any] = None,
) -> tuple[dict[str, dict[str, Any]], Optional[str]]:
    connector_names = [n for n in names if is_connector_name(n)]
    if not connector_names or not connections_in_scope(current_tool_defs):
        return {}, None
    try:
        if connector_describe is None:
            from tools.connectors.gateway.bridge import connector_describe as describe

            connector_describe = functools.partial(describe, call=call)
        leg = connector_describe(connector_names)
        if leg.failure:
            return {}, leg.failure
        tools = leg.payload.get("tools")
        if isinstance(tools, dict):
            return tools, None
        return {}, (UNREACHABLE if leg.payload else None)
    except Exception:
        logger.warning("connector describe merge failed (D32)", exc_info=True)
        return {}, UNREACHABLE
