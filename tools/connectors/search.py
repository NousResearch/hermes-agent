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

    parameters = model_parameters(name, schema.get("input_schema"), schema.get("file_downloadable"))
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


def _entries(slugs: list[str], schemas: dict[str, Any]) -> list[CatalogEntry]:
    picked: dict[str, tuple[str, CatalogEntry]] = {}
    for slug in slugs:
        schema = schemas.get(slug)
        if not isinstance(schema, dict) or not schema.get("connector"):
            continue
        connector = schema["connector"].lower()
        name = format_connector_name(connector, slug)
        prior = picked.get(name)
        if prior is not None:
            reaches = vendor_slug_candidates(connector, name.split("__", 2)[2])[0]
            if prior[0] != slug:
                logger.warning("connector %s: vendor slugs %s and %s both compose to %s, which reaches %s",
                               connector, prior[0], slug, name, reaches)
            if prior[0] == slug or slug != reaches:
                continue
        picked[name] = (slug, _connector_entry(name, connector, schema))
    return [entry for _, entry in picked.values()]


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
        for i, group in enumerate(hits["results"][:len(queries)]):
            if not isinstance(group, dict) or group.get("use_case") not in (None, "", queries[i]):
                continue
            entries = _entries(group.get("tools") or [], hits["schemas"])
            groups[i] = ConnectorGroup(entries, services, failures or (("composio",) if group.get("error") else ()))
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
