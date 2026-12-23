"""The gate's decision-model step: score a guarded command, log it, and say what it would add.

Log-only: the score never decides anything, it is appended to what a human is shown, and every
run that calls the scorer leaves one record in the log. Called only once a command would otherwise
reach a human prompt; skipped outside the documented flagged-only scope (no findings), with the
block absent or disabled, for read-only commands, and for unreadable commands (those findings only
a person may decide). Nothing here raises into the gate.
"""

from __future__ import annotations

import logging

from agent.redact import redact_sensitive_text
from approval import context as approval_context
from approval import decision_model, decision_model_notify

logger = logging.getLogger("approval.gate")


def _decision_model_step(command: str, findings: list[tuple[str, str]],
                         pending: tuple[list[str], str] | None, unread: bool,
                         session_key: str) -> str:
    """Score *command* with the decision model and return its opinion for the card."""
    try:
        config = approval_context._get_approval_config().get("decision_model") or {}
        if not isinstance(config, dict) or not config or config.get("enabled") is not True:
            return ""
        if not findings:
            return ""
        if unread:
            return ""
        if decision_model.read_only_command(command, config.get("read_prefixes") or []):
            return ""
        errors: list[str] = []
        result = decision_model.score_command(
            command, config, on_error=lambda kind, text: errors.append(f"{kind}: {text}"))
        verdict = decision_model.decide(result, config)
        record = decision_model.new_record(
            result, command, findings, config, verdict,
            session_id=session_key, error=errors[0] if errors else None)
        decision_model.append_log(record)
        if decision_model_notify.note_result(result is not None, session_key):
            decision_model_notify.deliver_down(session_key)
        # Calibration notice: every scored command that runs without a prompt is shown with its id.
        if pending is None and result is not None and config.get("calibration_notice") is True:
            # The notice carries the same redacted command the card does; the log keeps what was
            # scored. A redaction failure skips the notice, never the raw text.
            try:
                notice_record = {**record,
                                 "command": redact_sensitive_text(record.get("command") or "", force=True)}
            except Exception as exc:
                logger.debug("Decision model calibration redaction failed (%s: %s)",
                             type(exc).__name__, exc, exc_info=True)
            else:
                decision_model_notify.deliver_calibration(session_key, notice_record, config)
        return "" if verdict.disposition == "model_unavailable" else verdict.reason
    except Exception as exc:
        logger.warning("Decision model step failed (%s: %s); the existing gate applies",
                       type(exc).__name__, exc, exc_info=True)
        return ""
