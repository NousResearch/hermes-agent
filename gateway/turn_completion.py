"""Record a claimed turn's completion where the gateway accepts its result (#164405, #166028).

Every producer (the agent loop and its finalizer, the native codex_app_server turn, the summary
accepted at budget exhaustion, the gateway's own fallback transcript writer) funnels into one place:
the native admission settle path, where ``prepare_result`` turns the agent's result into the
outcome the admission settles with. When that outcome is ``completed`` (exactly the answer the
gateway delivers), the turn's final reply is recorded as its completion, just before the settle
commits. Interim drafts, interrupted and failed turns never get there as ``completed``.

Identity is the uid only, never text. Every writer of the final reply mints its uid at write time
(the agent's flush, ``agent/session_persistence._mint_final_reply_uids``; the gateway's fallback
writer, ``gateway/run_turn_persistence._mint_final_uid``), and the result carries it as
``final_message_uid``, fixed before any presentation change (auto-media, formatting). The record is
written only when that exact uid is durable, active and in the admission's lineage; otherwise
nothing is recorded and the turn gets the "may have partly run" note. A crash after the reply is
durable but before this point gives that note too, never a false completion.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def record_accepted_completion(store: Any, row: dict, outcome: str, captured: Any) -> bool:
    """At the gateway's acceptance point: a ``completed`` outcome records the claimed execution's
    completion against the result's canonical ``final_message_uid``."""
    if outcome != 'completed' or type(row.get('generation')) is not int:
        return False
    value = (captured or {}).get('result') or {}
    uid = value.get('final_message_uid')
    if not isinstance(uid, str) or not uid:
        return False
    from persistence.conversation.turn_completion import TurnCompletion
    completion = TurnCompletion(str(row['admission_id']), row['generation'])
    try:
        return bool(store.messages.record_turn_completion(row['target_session_id'], completion, uid))
    except Exception:
        logger.warning('Turn completion for admission %s not recorded', row['admission_id'], exc_info=True)
        return False
