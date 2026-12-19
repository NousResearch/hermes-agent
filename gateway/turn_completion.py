"""Record a claimed turn's completion where the gateway accepts its result (#164405, #166028).

Every producer (the agent loop and its finalizer, the native codex_app_server turn, the summary
accepted at budget exhaustion, the gateway's own fallback transcript writer) funnels into one place:
the native admission settle path, where ``prepare_result`` turns the agent's result into the
outcome the admission settles with. When that outcome is ``completed`` (exactly the answer the
gateway delivers), the turn's final reply is recorded as its completion, just before the settle
commits. Interim drafts, interrupted and failed turns never get there as ``completed``.

Identity is the uid only, never text, position or inference. The final reply uid is the identity
of the row a producer explicitly ACCEPTED as this turn's answer (``agent/turn_finalizer.accept_reply``):
the model text exit with real final content after every stop gate said finish, the iteration-budget
summary or its deliberate reuse of a withheld draft, and the codex app-server final. The uid is
minted on that row at acceptance, so its writer (the agent's flush, or the gateway's fallback
writer) persists it under that identity, and it is carried as a value to the result's
``final_message_uid`` before any presentation change. No-reply exits (empty_response_exhausted, the
"(empty)" sentinel, "No reply", the explainer), stream-recovered partials, refusals, errors and
history-only early returns accept nothing, so they carry no uid. The record is written only when
that exact uid is durable, active and in the admission's lineage; otherwise nothing is recorded and
the turn gets the "may have partly run" note. A crash after the reply is durable but before this
point gives that note too, never a false completion.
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
