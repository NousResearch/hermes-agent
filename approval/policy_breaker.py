"""The denial circuit breaker for refusals by ``approvals.<ctx>_mode: deny`` (cron, -q, unattended).

Same tally and threshold as the smart-approval breaker in ``approval.gate``. Only the tool-result
text changes: what is allowed or denied does not, and the turn is never ended.
"""

from __future__ import annotations

import logging

from agent.message_metadata import current_turn_token
from approval.context import get_current_session_key

logger = logging.getLogger("approval.gate")


def policy_denial_addendum() -> str:
    """Count one policy refusal; the stop text once the turn reached the threshold, else ''.

    Counted per turn: no approval can reset the count where nobody is present, so a session key
    that lives on (a webhook route, a chat Hermes wakes) would open every later run already tripped.
    """
    from approval import gate

    session_key = get_current_session_key()
    count = gate._record_denial(f"{session_key}#{current_turn_token()}")
    threshold = gate._get_denial_breaker_threshold()
    if threshold <= 0 or count < threshold:
        return ""
    logger.warning("Approval-policy circuit breaker tripped for session %s: %d denials in one turn (threshold %d)",
                   session_key, count, threshold)
    return (f" CIRCUIT BREAKER: the approval policy has now blocked {count} actions in this run and nobody is "
            "present to approve them. STOP attempting variations of this operation; the policy will not change "
            "during this run. Continue only with work that does not need it, and report the blocked operation.")
