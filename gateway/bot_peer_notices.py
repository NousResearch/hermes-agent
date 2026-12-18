"""What the runtime itself may send to the author of an inbound message (#137027).

A bot peer reads every message in its chat as a new inbound turn, so a runtime-written notice (busy
ack, redirect, status, progress, warnings, failure copy, delegation failures) sent to it starts a
turn there, whose reply starts one here. The model's own reply is the only thing a bot peer gets.
Every automatic-notice egress asks ``automatic_notices_allowed``; none re-derives the rule.
"""

from __future__ import annotations

from typing import Any


def automatic_notices_allowed(source: Any) -> bool:
    """False when the message came from a known bot (``SessionSource.is_bot``, a bool: the platform's
    bot flag or the adapter's ``bot_users`` opt-in). Anything but a real ``True`` is not a known bot."""
    return getattr(source, "is_bot", False) is not True


def is_exhausted_empty_terminal(result: dict, text: str) -> bool:
    """True when the turn exited ``empty_response_exhausted`` and ``text`` is only its runtime terminal:
    the ``(empty)`` sentinel or the canonical explainer, judged by the cron scheduler's own matcher
    (``is_turn_explainer_reply``). That matcher ignores outer whitespace and also accepts the generic
    model label, since the producer falls back to it when the agent has no model name; both are still
    runtime text, never model words. Any added text (a partial answer) is not a terminal.
    """
    from agent.turn_explainers import is_turn_explainer_reply

    model = str(result.get("model") or "")
    return result.get("turn_exit_reason") == "empty_response_exhausted" and (
        text == "(empty)" or is_turn_explainer_reply(text, "empty_response_exhausted", model=model))


def runtime_copy_withheld(source: Any, result: dict, text: str) -> bool:
    """True when ``source`` (the author of the message this text replies to) is a known bot and ``text``
    is runtime copy rather than the model's words: a failed turn's text, the ``(empty)`` sentinel or an
    exhausted empty terminal. Every egress that can carry a turn's final text (stream adoption and its
    reconcile, the queued first reply, final shaping) asks this before sending. Streamed partial
    answers already on screen are not ``text`` here and stay."""
    return not automatic_notices_allowed(source) and (
        bool(result.get("failed")) or text == "(empty)" or is_exhausted_empty_terminal(result, text))
