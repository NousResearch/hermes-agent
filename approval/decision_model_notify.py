"""Plain text the decision gate pushes at a chat, and the count of model calls that went unanswered.

:func:`notice_model_pass` says what the model passed, how strongly, which rule carried the score and
how to disagree with it (:func:`approval.decision_model_feedback` holds the answer);
:func:`notice_model_down` says the model stopped answering, so approvals are back to the normal
prompt. :func:`note_result` is the per-profile streak behind that second notice.

Delivery goes through the session's registered notice callback (``approval.gate``
``register_gateway_notice``), which each surface publishes beside its approval callback; a surface
with no text sender publishes none, and the notice is dropped. Best-effort throughout: nothing here
raises into the gate.
"""

from __future__ import annotations

import logging
import threading

from agent.i18n import t

logger = logging.getLogger("approval.gate")

# The notice is one chat line per part: a command longer than this is an excerpt, and the record keeps
# the whole (already truncated) command for anyone who asks by id.
COMMAND_LIMIT = 200
# Consecutive unanswered calls before the chat is told approvals are back to the normal prompt, and
# the step between repeats after that: one notice per outage, not one per command.
DOWN_AFTER = 5
DOWN_EVERY = 50

_lock = threading.Lock()
_streak = 0
# The last count at which the down notice fired; 0 before the first one.
_notified_at = 0


def _excerpt(command: str) -> str:
    """The command as one line, at most :data:`COMMAND_LIMIT` characters."""
    text = " ".join(str(command or "").split())
    if len(text) > COMMAND_LIMIT:
        text = text[:COMMAND_LIMIT - 1].rstrip() + "…"
    return text


def notice_model_pass(command: str, score: float | None, rule_name: str = "",
                      policy_line: str = "", verdict_id: str = "") -> str:
    """What the model passed: the command, the score, the top rule and its policy line, and the id.

    The id is not meant to be typed from memory — it is in the log record — but it names the exact
    pass ``gate ok`` / ``gate wrong`` answer, and the hint carries it so a copied message works.
    """
    try:
        shown_score = f"{float(score):.2f}" if isinstance(score, (int, float)) else "unscored"
    except (TypeError, ValueError):
        shown_score = "unscored"
    rule = t("gateway.gate.notice_rule", rule=rule_name, policy=policy_line) if rule_name else \
        t("gateway.gate.notice_no_rule")
    head = t("gateway.gate.notice_pass_head", score=shown_score, rule=rule)
    hint = t("gateway.gate.notice_pass_hint", verdict_id=verdict_id or "?")
    return "\n".join((head, f"```\n{_excerpt(command)}\n```", hint))


def notice_calibration(record: dict, config: dict) -> str:
    """A scored command that ran without a prompt, for the calibration period.

    Carries the record's id so ``gate ok`` / ``gate wrong`` can answer a pass nobody was asked
    about; the top rule is named by its policy text, not by an index.
    """
    from approval import decision_model

    try:
        shown_score = f"{float(record.get('gate')):.2f}"
    except (TypeError, ValueError):
        shown_score = "unscored"
    rule_name, policy_line = decision_model.top_rule(record if isinstance(record, dict) else {}, config)
    if rule_name:
        try:
            rule_score = f"{float((record.get('rules') or {}).get(rule_name, 0.0)):.2f}"
        except (TypeError, ValueError):
            rule_score = "0.00"
        rule = t("gateway.gate.notice_rule_at", policy=policy_line, score=rule_score)
    else:
        rule = t("gateway.gate.notice_no_rule")
    head = t("gateway.gate.notice_calibration_head", score=shown_score, rule=rule)
    hint = t("gateway.gate.notice_calibration_hint", verdict_id=str(record.get("id") or "?"))
    return "\n".join((head, f"```\n{_excerpt(str(record.get('command') or ''))}\n```", hint))


def deliver_calibration(session_key: str, record: dict, config: dict) -> bool:
    """:func:`notice_calibration` handed to :func:`deliver`; True when a transport took it."""
    try:
        return deliver(session_key, notice_calibration(record, config))
    except Exception as exc:
        logger.debug("decision gate: calibration notice failed (%s: %s)", type(exc).__name__, exc)
        return False


def notice_model_down(session_key: str = "") -> str:
    """The chat is told the model stopped answering, once per outage (and every 50 calls after).

    *session_key* is the chat the notice belongs to; the text itself is the same for every chat, so
    it is accepted for the caller's symmetry with the pass notice and not read.
    """
    return t("gateway.gate.notice_down")


def note_result(answered: bool, session_key: str = "") -> bool:
    """Count one model call; True when the down notice is due.

    A score resets the streak. Unanswered calls fire at :data:`DOWN_AFTER` and then every
    :data:`DOWN_EVERY` more (5, 55, 105, ...), so a long outage says so once in a while without
    turning every command into a message.
    """
    global _streak, _notified_at
    with _lock:
        if answered:
            _streak, _notified_at = 0, 0
            return False
        _streak += 1
        if _streak == DOWN_AFTER or (_streak > DOWN_AFTER and (_streak - DOWN_AFTER) % DOWN_EVERY == 0):
            _notified_at = _streak
            return True
        return False


def streak() -> tuple[int, int]:
    """``(consecutive unanswered calls, the count the last notice fired at)``."""
    with _lock:
        return _streak, _notified_at


def reset_streak() -> None:
    """Forget the streak (a new profile scope, or a test)."""
    global _streak, _notified_at
    with _lock:
        _streak, _notified_at = 0, 0


def deliver(session_key: str, text: str) -> bool:
    """Hand *text* to the session's chat; False when its surface published no text sender.

    The transport is the session's registered notice callback (``approval.gate``
    ``register_gateway_notice``): the gateway turn runner registers one that posts the line through
    the adapter answering the chat, and the classic CLI registers its own line printer. Both are
    called from the agent thread, so both do their own hop. Nothing here raises: a notice is never
    worth blocking the gate, and a surface that cannot show one just loses it.
    """
    try:
        from approval.gate import _gateway_notice_cb
        callback = _gateway_notice_cb(session_key)
    except Exception as exc:
        logger.debug("decision gate: notice transport lookup failed (%s: %s)", type(exc).__name__, exc)
        return False
    if callback is None:
        logger.debug("decision gate: no notice transport for session %s", session_key)
        return False
    try:
        callback(text)
    except Exception as exc:
        logger.debug("decision gate: notice transport failed (%s: %s)", type(exc).__name__, exc)
        return False
    return True


def deliver_pass(session_key: str, command: str, score: float | None, rule_name: str = "",
                 policy_line: str = "", verdict_id: str = "") -> bool:
    """:func:`notice_model_pass` handed to :func:`deliver`; True when a transport took it."""
    try:
        return deliver(session_key, notice_model_pass(command, score, rule_name, policy_line, verdict_id))
    except Exception as exc:
        logger.debug("decision gate: pass notice failed (%s: %s)", type(exc).__name__, exc)
        return False


def deliver_down(session_key: str) -> bool:
    """:func:`notice_model_down` handed to :func:`deliver`; True when a transport took it."""
    try:
        return deliver(session_key, notice_model_down(session_key))
    except Exception as exc:
        logger.debug("decision gate: down notice failed (%s: %s)", type(exc).__name__, exc)
        return False
