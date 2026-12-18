"""The ``/gate`` command's one body, shared by the gateway chat and the classic CLI.

``/gate ok|wrong|cancel <id>`` answers a decision-model pass by the id in its notice, and
``/gate status`` counts this profile's decision log. Only the record of the session that raised the
pass may be answered — an id names a record in a profile-wide log — so the caller passes its own
session key (the gateway's routing key for the chat, the approval session key in the CLI) and keeps
whatever authorization its surface applies (the gateway refuses a non-admin before calling here).
"""

from __future__ import annotations

import logging

from agent.i18n import t

from approval import decision_model, decision_model_feedback

logger = logging.getLogger("approval.gate")


def status_text() -> str:
    """What this profile's decision log and feedback log hold. Reads files: call off an event loop."""
    try:
        counts = decision_model.status_counts()
        feedback = decision_model_feedback.count_events()
    except Exception as exc:
        logger.debug("decision gate: status read failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return t("gateway.gate.status_failed", error=f"{type(exc).__name__}: {exc}"[:200])
    return t("gateway.gate.status", tail=decision_model.LOG_TAIL_LINES,
             records=counts["records"], passes=counts["passes"],
             prompts=counts["prompts"], feedback=feedback)


def run_gate_command(args: str, session_key: str) -> str:
    """Answer ``/gate <args>`` for *session_key*: the reply a surface returns to its chat.

    An unknown id, an id from another session and a bare command each answer with text, so no caller
    has to tell those apart. ``cancel`` acknowledges nothing yet: the hold window is a later step.
    """
    words = str(args or "").split()
    if not words:
        return t("gateway.gate.usage")
    action = words[0].lower()
    if action == "status":
        return status_text()
    if action not in ("ok", "wrong", "cancel") or len(words) < 2:
        return t("gateway.gate.usage")
    verdict_id = words[1]
    record = decision_model.find_record(verdict_id)
    if record is None:
        return t("gateway.gate.unknown_id", verdict_id=verdict_id)
    if str(record.get("session_id") or "") != str(session_key or ""):
        return t("gateway.gate.other_session", verdict_id=verdict_id)
    if action == "cancel":
        return t("gateway.gate.cancel_nothing", verdict_id=verdict_id)
    keys = [str(key) for key in (record.get("pattern_keys") or [])]
    command = str(record.get("command") or "")
    if action == "ok":
        decision_model_feedback.mark_ok(verdict_id, session_key=session_key,
                                        pattern_keys=keys, command=command)
        return t("gateway.gate.ok_done", verdict_id=verdict_id)
    decision_model_feedback.mark_wrong(session_key, keys, verdict_id=verdict_id, command=command)
    if not keys:
        return t("gateway.gate.wrong_no_class", verdict_id=verdict_id)
    return t("gateway.gate.wrong_done", verdict_id=verdict_id, classes=", ".join(keys))
