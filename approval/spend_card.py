"""The "Start this paid video?" card: consent to one priced job, asked through the approval gate.

Shown only where the gate would ask a person now. Yolo, ``approvals.mode: off`` and runs nobody watches
(cron, ``-q``, kanban workers, API clients) start the job as before; the caller reports the price instead.
"""

from __future__ import annotations

from approval import context as approval_context
from approval.context import get_current_session_key
from approval.gate import _ACTION_GATE, _bypass_honoured, _human_decision, _presence
from approval.schedule_card import schedule_card_skip_reason

SPEND_PATTERN_KEY = "paid_job"


def _nobody_to_ask() -> bool:
    """No person would see a card raised here, so raising one could only block or wrongly refuse the job."""
    if schedule_card_skip_reason(live=True) or approval_context.is_unwatched_local_turn():
        return True
    from agent.subagents.config import _subagent_auto_deny  # health: allow PLC0415 -- agent imports the gate
    callback, _is_cli, is_gateway, is_ask = _presence()
    return callback is _subagent_auto_deny and not (is_gateway or is_ask)


def ask_spend(*, display_target: str, description: str) -> dict | None:
    """The gate's result for one paid job, or None when nobody is asked here. Once or deny only: a yes covers
    this job and is never stored, so a later, pricier one asks again."""
    if _bypass_honoured(approval_context._get_approval_mode()) or _nobody_to_ask():
        return None
    approval_callback, is_cli, is_gateway, is_ask = _presence()
    result = _human_decision(
        _ACTION_GATE, command=display_target, description=description, pattern_key=SPEND_PATTERN_KEY,
        pattern_keys=[SPEND_PATTERN_KEY], session_key=get_current_session_key(), approval_callback=approval_callback,
        is_cli=is_cli, is_gateway=is_gateway, is_ask=is_ask, kind="spend", once_only=True)
    from agent.managed_worker import UNWATCHED_CAUSE  # health: allow PLC0415 -- agent imports the gate
    # A chat's worker cannot see who is watching: its owner withdraws the card when nobody could answer it.
    if result.get("outcome") == "cancelled" and UNWATCHED_CAUSE in str(result.get("message") or ""):
        return None
    return result
