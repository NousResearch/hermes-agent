"""Whether a person's own model switch is why a messaging chat no longer fits its model.

A chat that outgrew its model moves to a fresh session and is answered there (#9893, #137565). One that only a
switch to a smaller model made too big fits again after switching back, so it stays. The mark lives in the chat's
metadata: it survives a restart and compaction, and goes with ``/new``, ``/resume`` and an automatic reset. Only a
switch and a turn that ran out of context touch it."""

import logging
from typing import Any, Optional

from gateway.slash_access import is_peer_bot

logger = logging.getLogger("gateway.run")

_KEY = "person_model_switch"


def _last_answer(store: Any, session_key: Any) -> Optional[list]:
    """``[model, provider, address, calls]`` of the route that answered this chat last, as the agent ran it."""
    entry = store.lookup_by_session_key(session_key)
    usage = entry and store._persistence_for_session_id(entry.session_id).usage.recent_route(entry.session_id)
    if not usage:
        return None
    route = usage.route
    return [route.model, route.billing_provider or "", (route.billing_base_url or "").rstrip("/"), usage.api_call_count]


def mark_switch(runner: Any, session_key: str, source: Any = None) -> None:
    """A person switched this chat's model: remember what had answered it until then (blocking). *source* is the
    sender of a ``/model`` in the chat; a bot's switch removes the mark."""
    try:
        store = runner.session_store
        store.set_session_metadata(session_key, _KEY, None if is_peer_bot(source) else _last_answer(store, session_key))
    except Exception:  # health: allow BLE001 -- the switch itself stands; unmarked, the chat resets as any other
        logger.warning("Could not record the model switch of %s", session_key, exc_info=True)


def switch_unanswered(runner: Any, session_key: Optional[str], failed_route: Any) -> bool:
    """Whether a person switched this chat's model, nothing has answered it since, and *failed_route* (``(model,
    provider, address)``) is not the route that had. False when that cannot be told (blocking)."""
    try:
        store = runner.session_store
        mark = store.get_session_metadata(session_key, _KEY) if session_key and failed_route else None
        if not mark or mark != _last_answer(store, session_key):
            return False
        model, provider, address = failed_route
        return [model, provider or "", (address or "").rstrip("/")] != mark[:3]
    except Exception:  # health: allow BLE001 -- the person still gets the reply, and the chat resets as any other
        logger.warning("Could not read the model switch of %s", session_key, exc_info=True)
        return False
