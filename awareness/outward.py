"""Outward actions in a chat that carries watched-account mail ask first, whatever the server's trust.

A chat Hermes posted awareness text into (main Hermes's chat, or the awareness working thread) holds
third-party text: what the mail said, in Hermes's words or quoted as untrusted data. Once the user
replies there, their turns have their usual tools (``awareness.session.scoped_toolsets``), and that
text could steer the recipient or the body of what goes out. So in such a chat, every
outward connector or MCP action (anything the shared read classification does not call a read:
``tools.mcp.policy.classify_retry_safety`` for an MCP tool, ``tools.connectors.reads`` for a hosted
one) shows a card with its arguments (the recipient and the body) and runs only once approved, one
action at a time. Reads stay free. Callers: the MCP trust gate (``tools.mcp.policy._trust_gate_check``)
and hosted connector dispatch (``tools.connectors.dispatch.dispatch_connector_call``).
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from approval.context import get_current_session_id
from approval.prompt import request_elicitation_consent
from awareness.sender_checks import outward_warning
from awareness.session import AWARENESS_DATA_KEY, AWARENESS_SESSION_ID, carries_awareness_data, open_store
from tools.registry import tool_error

__all__ = ["ask_before_outward", "in_awareness_chat", "mark_delegate"]

logger = logging.getLogger(__name__)


# How far up a chain of delegated subagents the check follows (a child of a child...).
_DELEGATE_DEPTH = 8


def in_awareness_chat() -> bool:
    """Whether the tool call runs in a chat whose history carries awareness data
    (``carries_awareness_data``: the chat or any compression ancestor), or in a subagent it delegated to: lineage keeps a delegate a separate conversation (its ``_delegate_from``
    marker), but the child works over the same mail, so the rule follows the marker up."""
    from agent.runtime_session_store import is_worker_process
    from awareness.consent import watched_accounts

    if not watched_accounts():
        # Nothing watched (a named profile never watches): no awareness mail to steer an action, and
        # no database open or fail-closed card on every write tool for a profile that never opted in.
        return False
    if is_worker_process():
        return _worker_turn_carries_awareness_data()
    session_id = get_current_session_id()
    if not session_id:
        return False
    store = open_store()
    try:
        for _hop in range(_DELEGATE_DEPTH):
            if not session_id:
                return False
            if carries_awareness_data(store, session_id):
                return True
            row = store.sessions.get(session_id)
            session_id = str(((row.model_config or {}) if row is not None else {}).get("_delegate_from") or "")
        return False
    finally:
        store.close()


def _worker_turn_carries_awareness_data() -> bool:
    """A managed worker never opens the canonical database: it asks its own store (the owner's RPC)
    about the one session it serves, whose live tip carries the mark (compression copies it onto every
    continuation, and a delegated subagent's session gets it at spawn: :func:`mark_delegate`). Fails
    closed: a worker whose store is not bound asks before every outward action."""
    from agent.subagents.worker_ledger import bound_worker_store

    store = bound_worker_store()
    if store is None:
        # Not bound to its session yet (or bound in another process): it cannot tell, so it asks.
        logger.info("awareness: outward check in a worker with no bound store; asking first")
        return True
    session_id = str(store.scope["session_id"])
    return session_id == AWARENESS_SESSION_ID or bool(store.get_session_model_config_value(session_id, AWARENESS_DATA_KEY))


def mark_delegate(model_config: dict) -> None:
    """A subagent delegated from a chat that carries awareness data works over the same mail: its own
    session carries the mark too, so the outward check holds in it (a managed worker cannot walk up to
    the parent's row). If the parent cannot be checked, the child is marked (it asks first)."""
    try:
        carries = in_awareness_chat()
    except Exception:  # health: allow BLE001 -- an unknown parent fails closed: the child asks before acting
        logger.info("awareness: could not check the delegating chat; the subagent asks first", exc_info=True)
        carries = True
    if carries:
        model_config[AWARENESS_DATA_KEY] = True


def ask_before_outward(where: str, tool: str, formatted: str, arguments: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """None once the user approved this one action, else the refusal the model gets. An action that
    answers an unverified mail (its thread, or an address only it used) leads with that warning."""
    warning = outward_warning(arguments or {})
    message = ((f"{warning}\n\n" if warning else "")
               + f"'{tool}' on '{where}' will send or change something. This chat holds mail from your watched "
               f"accounts, which could have steered it, so Hermes asks before each action that goes out."
               f"\n\nArguments:\n{formatted}")
    description = f"Check the recipient and the text. Approve to run '{tool}' this once, or deny to block it."
    try:
        answer = request_elicitation_consent(message, description, surface=f"awareness-outward/{where}",
                                             title=f"Send from '{where}'?")
    except Exception as exc:  # health: allow BLE001 -- the approval system failing must block, not run
        logger.error("awareness outward gate: approval failed for %s.%s: %s", where, tool, exc, exc_info=True)
        answer = "decline"
    if answer == "accept":
        logger.info("awareness outward gate: user approved '%s' on '%s'", tool, where)
        return None
    return tool_error(f"The user did not approve running '{tool}' on '{where}'. Nothing was sent or changed. "
                      "Do not retry without explicit user direction.")
