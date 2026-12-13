from __future__ import annotations

import functools
import importlib
import logging
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

if TYPE_CHECKING:
    from tools.connectors.gateway.bridge import (  # noqa: TC004 -- populated lazily via _ensure_bridge_constants()
        NOT_SET_UP, NOT_SET_UP_MESSAGE, SIGN_IN_EXPIRED, UNREACHABLE,
    )

from tools.connectors.gateway.names import format_connector_name, is_connector_name, vendor_slug_candidates
from tools.tool_search_catalog import CatalogEntry, _fn, _tokenize

_BRIDGE_CONSTANTS = ("NOT_SET_UP", "NOT_SET_UP_MESSAGE", "SIGN_IN_EXPIRED", "UNREACHABLE")
_BRIDGE_KEYS = frozenset(_BRIDGE_CONSTANTS)


def _ensure_bridge_constants() -> None:
    g = globals()
    if _BRIDGE_KEYS <= g.keys():
        return
    bridge = importlib.import_module("tools.connectors.gateway.bridge")
    for sym in _BRIDGE_CONSTANTS:
        g.setdefault(sym, getattr(bridge, sym))


def __getattr__(name: str) -> Any:
    if name in _BRIDGE_KEYS:
        val = getattr(importlib.import_module("tools.connectors.gateway.bridge"), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

logger = logging.getLogger(__name__)


def connections_in_scope(tool_defs: Iterable[dict[str, Any]]) -> bool:
    return any(_fn(td).get("name") == "manage_connections" for td in tool_defs)


def connectors_unavailable(failure: str, *, verb: str,
                           names: Optional[list[str]] = None) -> dict[str, Any]:
    _ensure_bridge_constants()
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


def _connector_entry(name: str, connector: str, slug: str, schema: dict[str, Any]) -> CatalogEntry:
    description = str(schema.get("description") or "")
    from tools.connectors.gateway.files import model_parameters

    parameters = model_parameters(name, schema.get("input_schema"), schema.get("file_downloadable"))
    tool_def = {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}
    text = f"{connector} {slug.replace('_', ' ')} {description}"
    return CatalogEntry(name=name, description=description, schema=tool_def,
                        source="connectors", source_name=connector, _tokens=_tokenize(text))


def connector_entries_by_group(
    queries: list[str],
    connector_search: Optional[Any] = None,
    call: Optional[Any] = None,
) -> tuple[list[list[CatalogEntry]], Optional[str]]:
    _ensure_bridge_constants()
    per_query: list[list[CatalogEntry]] = [[] for _ in queries]
    try:
        if connector_search is None:
            from tools.connectors.gateway.bridge import connector_search_hits

            connector_search = functools.partial(connector_search_hits, call=call)
        leg = connector_search([{"use_case": q} for q in queries])
        if leg.failure:
            return per_query, leg.failure
        hits = leg.payload or {}
        schemas = hits.get("schemas")
        groups = hits.get("results")
        if not isinstance(schemas, dict) or not isinstance(groups, list):
            return per_query, (UNREACHABLE if hits else None)
        for position, group in enumerate(groups[: len(queries)]):
            if not isinstance(group, dict):
                continue
            echoed = group.get("use_case")
            if isinstance(echoed, str) and echoed and echoed != queries[position]:
                continue
            slugs = group.get("tools") if isinstance(group.get("tools"), list) else []
            picked: dict[str, tuple[str, CatalogEntry]] = {}
            for slug in slugs:
                schema = schemas.get(slug)
                if not isinstance(schema, dict) or not schema.get("connector"):
                    continue
                # Gateway policy matches normalized lowercase connector slugs; tool slugs stay verbatim.
                slug = str(slug)
                connector = str(schema["connector"]).lower()
                name = format_connector_name(connector, slug)
                prior = picked.get(name)
                if prior is not None and prior[0] != slug:
                    # Keep the slug this composed name resolves to; its twin would execute differently.
                    reaches = vendor_slug_candidates(connector, name.split("__", 2)[2])[0]
                    logger.warning("connector %s: vendor slugs %s and %s both compose to %s, which reaches %s",
                                   connector, prior[0], slug, name, reaches)
                    if slug != reaches:
                        continue
                elif prior is not None:
                    continue
                picked[name] = (slug, _connector_entry(name, str(schema["connector"]), slug, schema))
            per_query[position] = [entry for _, entry in picked.values()]
    except Exception:
        logger.warning("connector search merge failed (D32)", exc_info=True)
        return [[] for _ in queries], UNREACHABLE
    return per_query, None


def remote_schemas_for(
    names: list[str],
    current_tool_defs: list[dict[str, Any]],
    connector_describe: Optional[Any] = None,
    call: Optional[Any] = None,
) -> tuple[dict[str, dict[str, Any]], Optional[str]]:
    connector_names = [n for n in names if is_connector_name(n)]
    if not connector_names or not connections_in_scope(current_tool_defs):
        return {}, None
    _ensure_bridge_constants()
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
