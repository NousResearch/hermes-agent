"""The refused-route marker on a user row (#176778), kept inside ``display_metadata`` so it is never sent to a model.

agent/refused_routes.py writes and reads it. The gateway rebuilds a leaner history and folds adjacent
user rows before each turn; the marker has to survive both."""
from __future__ import annotations

from typing import Any, Mapping, MutableMapping

from session_rules.user_provenance import row_provenance_tag

REFUSED_ROUTES_KEY = "content_refused_routes"
# Replay drops ``display_kind``; this keeps a background turn from counting as one the user watched.
BACKGROUND_TURN_KEY = "background_turn"


def refused_routes(row: Mapping[str, Any]) -> list[list[str]]:
    metadata = row.get("display_metadata")
    return [list(route) for route in metadata.get(REFUSED_ROUTES_KEY) or ()] if isinstance(metadata, Mapping) else []


def is_background_turn(row: Mapping[str, Any]) -> bool:
    metadata = row.get("display_metadata")
    return row_provenance_tag(row) == "notice" or (
        isinstance(metadata, Mapping) and metadata.get(BACKGROUND_TURN_KEY) is True)


def replay_refused_route_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """The ``display_metadata`` keys a rebuilt user row keeps."""
    if row.get("role") != "user":
        return {}
    fields: dict[str, Any] = {REFUSED_ROUTES_KEY: routes} if (routes := refused_routes(row)) else {}
    return {**fields, BACKGROUND_TURN_KEY: True} if is_background_turn(row) else fields


def fold_refused_routes(target: MutableMapping[str, Any], absorbed: Mapping[str, Any]) -> None:
    """*target* takes over *absorbed*'s text, so it takes over the routes that refused it."""
    routes = refused_routes(target)
    added = [route for route in refused_routes(absorbed) if route not in routes]
    if added:
        target["display_metadata"] = {**(target.get("display_metadata") or {}), REFUSED_ROUTES_KEY: routes + added}
