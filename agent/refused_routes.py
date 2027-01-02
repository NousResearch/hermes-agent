"""Routes that refused content still in the conversation (#176778).

A refusal is deterministic for the unchanged thread, so a route that refused must not be asked again
while the refused turn is in context. The marker lives on that turn's user row, not on the agent: the
gateway evicts the agent after a fallback turn, and undo/compaction that drops the row lifts the marker.
So does picking the model again (``/model``): the user's choice is tried, and marked anew if it refuses."""
from __future__ import annotations

import logging
from typing import Any

from agent.agent_init_session import agent_interface
from agent.error_classifier import FailoverReason
from hermes_cli.route_identity import normalize_route_base_url
from persistence.conversation.messages import ConversationRequest
from session_rules.refused_routes import REFUSED_ROUTES_KEY, is_background_turn, refused_routes
from session_rules.turns import flatten_message_text

logger = logging.getLogger(__name__)


def _route(provider: Any, model: Any, base_url: Any) -> list[str]:
    return [str(provider or "").strip().lower(), str(model or "").strip(), normalize_route_base_url(base_url or "")]


def live_route(agent: Any) -> list[str]:
    return _route(agent.provider, agent.model, agent.base_url)


def mark_refused_route(agent: Any, route: list[str]) -> None:
    """Record on this turn's user row (memory and store) that *route* refused and a fallback took over."""
    row = getattr(agent, "_current_turn_staged", None)
    if not isinstance(row, dict):
        return
    if route[1] == getattr(agent, "_picked_model", None):
        agent._picked_model = None
    routes = refused_routes(row)
    if route in routes:
        return
    routes.append(route)
    row["display_metadata"] = {**(row.get("display_metadata") or {}), REFUSED_ROUTES_KEY: routes}
    from agent.session_persistence import _persist_lock  # that module imports this one through the runtime helpers
    with _persist_lock(agent):
        row_id, store = row.get("_row_id"), agent_interface(agent)
        if not isinstance(row_id, int) or store is None:
            return
        try:
            store.messages.merge_message_display_metadata(
                agent.session_id, row_id, display_kind=None, display_metadata={REFUSED_ROUTES_KEY: routes})
        except Exception:
            logger.warning("refused-route marker not saved for session=%s", agent.session_id or "none", exc_info=True)


def forget_refusals(store: Any, session_id: Any, model: Any) -> None:
    """The user picked *model*: drop its markers from the stored conversation, whichever provider served it."""
    if store is None or not session_id or not model:
        return
    try:
        for message in store.messages.read_conversation(session_id, ConversationRequest(include_row_ids=True)):
            row = message.as_openai_message()
            routes = refused_routes(row)
            kept = [route for route in routes if route[1] != model]
            if kept != routes:
                store.messages.merge_message_display_metadata(
                    session_id, row["_row_id"], display_kind=None, display_metadata={REFUSED_ROUTES_KEY: kept})
    except Exception:
        logger.warning("refusals of the picked model not cleared for session=%s", session_id, exc_info=True)


def pick_model(agent: Any) -> None:
    """``switch_model`` committed on a live agent, whose caller may still hold the marked rows in memory."""
    agent._picked_model = agent.model
    forget_refusals(agent_interface(agent), getattr(agent, "session_id", None), agent.model)


def _turns(history: Any) -> list[tuple[dict, tuple[str, bool]]]:
    """``(user row, (its text, whether tool results follow it))`` for each user turn in *history*."""
    turns: list[tuple[dict, tuple[str, bool]]] = []
    for row in history or ():
        if not isinstance(row, dict):
            continue
        if row.get("role") == "user":
            turns.append((row, (flatten_message_text(row.get("content")).strip(), False)))
        elif row.get("role") == "tool" and turns:
            turns[-1] = (turns[-1][0], (turns[-1][1][0], True))
    return turns


def _stored_refusals(agent: Any, history: Any) -> list[dict]:
    """An API client sends the conversation back without the markers: the stored rows that carry one, for
    the turns still in *history*. A turn sent back without its tool results does not count, since the
    refused content may have been in them."""
    store, sent = agent_interface(agent), {key for _row, key in _turns(history)}
    if store is None or not sent or not agent.session_id:
        return []
    try:
        stored = [m.as_openai_message() for m in store.messages.read_conversation(agent.session_id)]
    except Exception:
        logger.warning("refused-route markers not read for session=%s", agent.session_id, exc_info=True)
        return []
    return [row for row, key in _turns(stored) if key in sent and refused_routes(row)]


def load_refused_routes(agent: Any, history: Any) -> None:
    """Read the markers still in *history*, and whether the user has watched a turn since the refusal
    (a switch on a background wake turn shows no notice, so the next user turn must)."""
    routes: list[list[str]] = []
    announced = False
    if getattr(agent, "platform", None) == "api_server" and not any(refused_routes(row) for row, _key in _turns(history)):
        history = _stored_refusals(agent, history)
    for row in history or ():
        if not isinstance(row, dict) or row.get("role") != "user":
            continue
        routes.extend(route for route in refused_routes(row) if route[1] != getattr(agent, "_picked_model", None))
        announced = announced or bool(routes and not is_background_turn(row))
    agent._refused_routes, agent._refusal_switch_announced = routes, announced


def primary_refused(agent: Any) -> bool:
    refused, rt = getattr(agent, "_refused_routes", None), getattr(agent, "_primary_runtime", None) or {}
    return bool(refused) and _route(rt.get("provider"), rt.get("model"), rt.get("base_url")) in refused


def select_turn_route(agent: Any, history: Any) -> None:
    """Turn start: back to the primary, unless it refused content still in *history*; then past every
    route that did."""
    load_refused_routes(agent, history)
    if getattr(agent, "_fallback_activated", False) and primary_refused(agent):
        agent._fallback_index = 0  # as a restore would: an earlier fallback that failed once is eligible again
    else:
        agent._restore_primary_runtime()
    leave_refused_route(agent)


def leave_refused_route(agent: Any) -> None:
    agent._quiet_fallback_switch = agent._refusal_switch_announced
    try:
        while agent._refused_routes and live_route(agent) in agent._refused_routes:
            if not agent._try_activate_fallback(reason=FailoverReason.content_policy_blocked):
                return
    finally:
        agent._quiet_fallback_switch = False
