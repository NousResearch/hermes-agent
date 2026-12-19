"""Whether a crash-left reply is proven to be its turn's answer (#166028).

Crash-left reply recovery (``GatewayRunner._ledger_crash_left_replies``) delivers a reply persisted
before a crash instead of regenerating it. For a session whose turns run as admissions it may only
deliver a reply its own turn recorded as final (``persistence.conversation.turn_completion``).
"""
from __future__ import annotations

import logging

logger = logging.getLogger("gateway.run")


def reply_completed_its_turn(store, session_id, history) -> bool:
    """Whether the transcript's last visible row is a reply whose own turn recorded it as its final
    answer (``persistence.conversation.turn_completion``), in the transaction that persisted it.
    A reply copied past the claim by a compaction, or a streamed fragment cut short, has none."""
    visible = [m for m in history if m.get("role") not in ("session_meta", "system")]
    uid = visible[-1].get("message_uid") if visible else None
    try:
        persistence = store._persistence_for_session_id(session_id)
        if uid and persistence.messages.turn_completion(uid) is not None:
            return True
        # No record: a session whose turns run as admissions proves completion only by one. A
        # session with no admission at all (no claimed turn to prove) keeps the reply's own shape.
        return not persistence.admissions.list(session_id=session_id, pending_only=False)
    except Exception:
        logger.warning("Crash-left reply: completion record unreadable for %s", session_id, exc_info=True)
        return True  # unreadable store: the reply's own shape decides, as before records existed
