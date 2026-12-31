"""Whether a person's own model switch is why a messaging chat no longer fits its model.

A chat that outgrew its model moves to a fresh session and is answered there (#9893, #137565). One that only a
switch to a smaller model made too big fits again after switching back, so it stays. The mark lives in the route's
metadata: it survives a restart and compaction, and goes with ``/new``, ``/resume`` and an automatic reset."""

import logging
from typing import Any, Optional

from gateway.slash_access import is_peer_bot

logger = logging.getLogger("gateway.run")

_KEY = "person_model_switch"


def mark_switch(runner: Any, session_key: str, model: str, source: Any = None) -> None:
    """A person switched this chat to *model* (blocking: reads the usage rows). *source* is the sender of a
    ``/model`` in the chat; a bot's switch, or a chat no other model has answered, leaves no mark."""
    store = getattr(runner, "session_store", None)
    if store is None:
        return
    try:
        pending = store.get_session_metadata(session_key, _KEY)
        answered: Optional[str] = (pending or {}).get("answered")
        if not pending and (entry := store.lookup_by_session_key(session_key)) is not None:
            route = store._persistence_for_session_id(entry.session_id).usage.recent_route(entry.session_id)
            answered = route.route.model if route is not None else None
        mark = {"answered": answered, "model": model} if answered and answered != model and not is_peer_bot(source) else None
        if mark != pending:
            store.set_session_metadata(session_key, _KEY, mark)
    except Exception:  # health: allow BLE001 -- the switch itself stands; unmarked, the chat resets as any other
        logger.warning("Could not record the model switch of %s", session_key, exc_info=True)


def switch_unanswered(runner: Any, session_key: Optional[str], model: Any) -> bool:
    """Whether *model* is what a person switched this chat to, and it has not completed a turn since."""
    store = getattr(runner, "session_store", None)
    mark = store.get_session_metadata(session_key, _KEY) if store is not None and session_key and model else None
    return bool(mark and mark["model"] == model)


def note_answer(runner: Any, session_key: Optional[str], model: Any, result: dict) -> None:
    """A turn ended: once the new model completed one, the chat fitted it, and later growth is not the switch's."""
    if (result.get("final_response") and not result.get("failed") and not result.get("interrupted")
            and switch_unanswered(runner, session_key, model)):
        runner.session_store.set_session_metadata(session_key, _KEY, None)
