"""Record a claimed turn's completion where the gateway accepts its result (#164405, #166028).

Every producer (the agent loop and its finalizer, the native codex_app_server turn, the summary
accepted at budget exhaustion, the gateway's own fallback transcript writer) funnels into one place:
the native admission settle path, where ``prepare_result`` turns the agent's result into the
outcome the admission settles with. When that outcome is ``completed`` (exactly the answer the
gateway delivers), the turn's final reply is recorded as its completion, just before the settle
commits. Interim drafts, interrupted and failed turns never get there as ``completed``, so they
never record.

The record names a durable reply only (``MessageRepository.record_turn_completion``). Every writer
of the turn has run by the time the result is settled, so a reply that is not durable here has no
writer left and gets no record. A crash after the reply is durable but before this point gives the
"may have partly run" notice at recovery, never a false completion.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _final_reply_uid(value: dict) -> str | None:
    """The accepted final reply's uid when the result's own messages end on it."""
    from persistence.conversation.turn_completion import is_final_reply
    final = value.get('final_response')
    for message in reversed(value.get('messages') or ()):
        if isinstance(message, dict) and message.get('role') == 'assistant':
            uid = message.get('message_uid')
            if isinstance(uid, str) and uid and is_final_reply(message) and message.get('content') == final:
                return uid
            return None
    return None


def record_accepted_completion(store: Any, row: dict, outcome: str, captured: Any, response: str = '') -> bool:
    """At the gateway's acceptance point: a ``completed`` outcome records the claimed execution's
    completion against its durable final reply (by uid, else by its text after the claim)."""
    if outcome != 'completed' or type(row.get('generation')) is not int:
        return False
    value = (captured or {}).get('result') or {}
    final = value.get('final_response') or response
    if not isinstance(final, str) or not final.strip():
        return False
    from persistence.conversation.turn_completion import TurnCompletion
    completion = TurnCompletion(str(row['admission_id']), row['generation'])
    session_id = value.get('session_id') or row['target_session_id']
    try:
        return bool(store.messages.record_turn_completion(
            session_id, completion, _final_reply_uid(value), final_text=final))
    except Exception:
        logger.warning('Turn completion for admission %s not recorded', row['admission_id'], exc_info=True)
        return False
