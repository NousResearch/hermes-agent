"""Plain text the decision gate pushes at a chat, and the count of model calls that went unanswered.

:func:`notice_model_pass` says what the model passed, how strongly, which rule carried the
score and how to disagree with it (:func:`approval.decision_model_feedback` holds the answer);
:func:`notice_calibration` shows a scored command that ran without a prompt, carrying the record
id a person can look the log up by; :func:`notice_model_down` says the model stopped answering:
no answer for the last five commands, approvals unchanged, scores missing from the decision log.
:func:`note_result` is the per-chat streak behind that second notice, kept per ``session_key`` so
one profile's failures never notify or reset another profile's chat.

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
# Consecutive unanswered calls before the chat is told the model is not answering — approvals
# unchanged, scores missing from the log — and the step between repeats after that: one notice per
# outage, not one per command.
DOWN_AFTER = 5
DOWN_EVERY = 50

_lock = threading.Lock()
# A chat's ``[consecutive unanswered calls, the count the last notice fired at]``, keyed by
# session_key; the empty key is the shared bucket for callers without one. Bounded so a long-lived
# gateway cannot accumulate a bucket per chat forever: the oldest key is dropped past the cap.
_STREAKS: dict[str, list[int]] = {}
_STREAK_LIMIT = 32


def _bucket(session_key: str) -> list[int]:
    """The mutable streak bucket for *session_key*, created on first use (oldest key evicted)."""
    key = session_key if isinstance(session_key, str) else ""
    bucket = _STREAKS.get(key)
    if bucket is not None:
        _STREAKS[key] = _STREAKS.pop(key)  # re-insert: newest last, so eviction drops the stalest
        return bucket
    if len(_STREAKS) >= _STREAK_LIMIT:
        del _STREAKS[next(iter(_STREAKS))]
    bucket = [0, 0]
    _STREAKS[key] = bucket
    return bucket


def _excerpt(command: str) -> str:
    """The command as one line, at most :data:`COMMAND_LIMIT` characters."""
    text = " ".join(str(command or "").split())
    if len(text) > COMMAND_LIMIT:
        text = text[:COMMAND_LIMIT - 1].rstrip() + "…"
    return text


def _number(value, default: str = "unscored") -> str:
    """A score to two decimals, or *default* when it is not a number."""
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return default


def _card(head: str, command: str, lines: list[str], hint: str) -> str:
    """One notice: a bold headline carrying the score, the command in a block, the reason, the log line."""
    return "\n".join([head, f"```\n{_excerpt(command)}\n```", *lines, hint])


def _score_head(score, config: dict, key: str = "gateway.gate.notice_head") -> str:
    """The headline: what the model scored, which band that is, where the ask line sits."""
    from approval.decision_model import DEFAULT_PASS_THRESHOLD, DEFAULT_PROMPT_THRESHOLD

    try:
        value = float(score)
    except (TypeError, ValueError):
        return t("gateway.gate.notice_head_unscored" if key == "gateway.gate.notice_head" else "gateway.gate.notice_pass_head_unscored")
    prompt_threshold = float(config.get("prompt_threshold", DEFAULT_PROMPT_THRESHOLD) or DEFAULT_PROMPT_THRESHOLD)
    pass_threshold = float(config.get("pass_threshold", DEFAULT_PASS_THRESHOLD) or DEFAULT_PASS_THRESHOLD)
    band = "low" if value < pass_threshold else ("high" if value >= prompt_threshold else "mid")
    return t(key, score=f"{value:.2f}", band=t(f"gateway.gate.notice_band_{band}"),
            prompt=f"{prompt_threshold:.2f}")


def notice_model_pass(command: str, score: float | None, rule_name: str = "",
                      policy_line: str = "", verdict_id: str = "", config: dict | None = None,
                      rule_score=None) -> str:
    """What the model passed over a flag: command, score line, the rule that carried it, the reply."""
    why = (t("gateway.gate.notice_why_rule", policy=policy_line, score=_number(rule_score, "0.00"))
           if policy_line else t("gateway.gate.notice_no_rule_why"))
    return _card(_score_head(score, config or {}, "gateway.gate.notice_pass_head"), command, [why],
                  t("gateway.gate.notice_pass_hint", verdict_id=verdict_id or "?"))


def notice_calibration(record: dict, config: dict) -> str:
    """A scored command that ran without a prompt, for the calibration period.

    Carries the record's id so ``gate ok`` / ``gate wrong`` can answer a pass nobody was asked
    about; the top rule is named by its policy text, not by an index.
    """
    from approval import decision_model

    record = record if isinstance(record, dict) else {}
    gate_score = record.get("gate")
    rule_name, policy_line = decision_model.top_rule(record, config)
    try:
        rule_score = float((record.get("rules") or {}).get(rule_name, 0.0))
    except (TypeError, ValueError):
        rule_score = 0.0
    if not policy_line:
        why = t("gateway.gate.notice_no_rule_why")
    elif rule_score >= 0.5:
        why = t("gateway.gate.notice_why_rule", policy=policy_line, score=f"{rule_score:.2f}")
    else:
        why = t("gateway.gate.notice_why_none", policy=policy_line, score=f"{rule_score:.2f}")
    return _card(_score_head(gate_score, config), str(record.get("command") or ""),
                  [why],
                  t("gateway.gate.notice_calibration_hint", verdict_id=str(record.get("id") or "?")))


def deliver_calibration(session_key: str, record: dict, config: dict) -> bool:
    """:func:`notice_calibration` handed to :func:`deliver`; True when a transport took it."""
    try:
        return deliver(session_key, notice_calibration(record, config))
    except Exception as exc:
        logger.debug("decision gate: calibration notice failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return False


def notice_model_down(session_key: str = "") -> str:
    """The chat is told the model stopped answering, once per outage (and every 50 calls after).

    *session_key* is the chat the notice belongs to; the text itself is the same for every chat, so
    it is accepted for the caller's symmetry with the pass notice and not read.
    """
    return t("gateway.gate.notice_down")


def note_result(answered: bool, session_key: str = "") -> bool:
    """Count one model call for *session_key*'s chat; True when that chat's down notice is due.

    Each chat keeps its own streak (the empty key is the shared bucket for callers without one),
    so one profile's failures never fire another profile's notice and one chat's score never
    resets another's streak. A score resets that chat's streak. Unanswered calls fire at
    :data:`DOWN_AFTER` and then every :data:`DOWN_EVERY` more (5, 55, 105, ...), so a long outage
    says so once in a while without turning every command into a message.
    """
    with _lock:
        bucket = _bucket(session_key)
        if answered:
            bucket[0], bucket[1] = 0, 0
            return False
        bucket[0] += 1
        if bucket[0] == DOWN_AFTER or (bucket[0] > DOWN_AFTER and (bucket[0] - DOWN_AFTER) % DOWN_EVERY == 0):
            bucket[1] = bucket[0]
            return True
        return False


def streak(session_key: str = "") -> tuple[int, int]:
    """``(consecutive unanswered calls, the count the last notice fired at)`` for *session_key*."""
    with _lock:
        bucket = _STREAKS.get(session_key if isinstance(session_key, str) else "")
        return (bucket[0], bucket[1]) if bucket is not None else (0, 0)


def reset_streak(session_key: str = "") -> None:
    """Forget *session_key*'s streak (a new profile scope, or a test)."""
    with _lock:
        _STREAKS.pop(session_key if isinstance(session_key, str) else "", None)


def deliver(session_key: str, text: str) -> bool:
    """Hand *text* to the session's chat; False when its surface published no text sender.

    The transport is the session's registered notice callback (``approval.gate``
    ``register_gateway_notice``): the gateway turn runner registers one that posts the line through
    the adapter answering the chat, and the classic CLI registers its own line printer. Both are
    called from the agent thread, so both do their own hop. Nothing here raises: a notice is never
    worth blocking the gate, and a surface that cannot show one just loses it.
    """
    try:
        from approval.notices import _gateway_notice_cb
        callback = _gateway_notice_cb(session_key)
    except Exception as exc:
        logger.debug("decision gate: notice transport lookup failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return False
    if callback is None:
        logger.debug("decision gate: no notice transport for session %s", session_key)
        return False
    try:
        callback(text)
    except Exception as exc:
        logger.debug("decision gate: notice transport failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return False
    return True


def deliver_pass(session_key: str, command: str, score: float | None, rule_name: str = "",
                 policy_line: str = "", verdict_id: str = "", config: dict | None = None,
                 rule_score=None) -> bool:
    """:func:`notice_model_pass` handed to :func:`deliver`; True when a transport took it."""
    try:
        return deliver(session_key, notice_model_pass(command, score, rule_name, policy_line, verdict_id,
                                                     config, rule_score))
    except Exception as exc:
        logger.debug("decision gate: pass notice failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return False


def deliver_down(session_key: str) -> bool:
    """:func:`notice_model_down` handed to :func:`deliver`; True when a transport took it."""
    try:
        return deliver(session_key, notice_model_down(session_key))
    except Exception as exc:
        logger.debug("decision gate: down notice failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return False
