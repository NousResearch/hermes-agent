"""The denial circuit breaker for refusals by ``approvals.<ctx>_mode: deny`` (cron, -q, unattended).

Same tally and threshold as the smart-approval breaker in ``approval.denial_breaker``. Only the tool-result
text changes: what is allowed or denied does not, and the turn is never ended.
"""

from __future__ import annotations

import logging
from typing import Any

from agent.message_metadata import current_turn_token
from approval.context import get_current_session_key

logger = logging.getLogger("approval.gate")


def policy_denial(message: str) -> dict[str, Any]:
    """Count one policy refusal and return its verdict fields: ``message``, which gains the stop text
    once the turn reached the threshold, together with ``POLICY_STOP_KEY`` so the tool result can say so.

    Counted per turn: no approval can reset the count where nobody is present, so a session key
    that lives on (a webhook route, a chat Hermes wakes) would open every later run already tripped.
    Outside a turn there is no boundary to reset at either, so nothing is counted there.
    """
    from approval import denial_breaker
    from tools.results import POLICY_STOP_KEY

    turn = current_turn_token()
    if turn is None:
        return {"message": message}
    session_key = get_current_session_key()
    count = denial_breaker._record_denial(f"{session_key}#{turn}")
    threshold = denial_breaker._get_denial_breaker_threshold()
    if threshold <= 0 or count < threshold:
        return {"message": message}
    logger.warning("Approval-policy circuit breaker tripped for session %s: %d denials in one turn (threshold %d)",
                   session_key, count, threshold)
    return {"message": message + (
        f" CIRCUIT BREAKER: the approval policy has now blocked {count} actions in this run and nobody is "
        "present to approve them. STOP attempting variations of this operation; the policy will not change "
        "during this run. Continue only with work that does not need it, and report the blocked operation."),
        POLICY_STOP_KEY: True}
