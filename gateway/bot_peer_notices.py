"""What the runtime itself may send to the author of an inbound message (#137027).

A bot peer reads every message in its chat as a new inbound turn, so a runtime-written notice (busy
ack, redirect, status, progress, warnings, failure copy, delegation failures) sent to it starts a
turn there, whose reply starts one here. The model's own reply is the only thing a bot peer gets.
Every automatic-notice egress asks ``automatic_notices_allowed``; none re-derives the rule.
"""

from __future__ import annotations

from typing import Any

from agent.turn_failure_copy import without_provider_text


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


def without_provider_text_in_chat(source: Any, result: dict, text: str) -> str:
    """``text`` as a chat shows a failed turn: everybody in the chat reads it, so the provider's own
    error text is left out (``without_provider_text``). Local and programmatic surfaces keep it."""
    from gateway.run import _gateway_surface_passes_raw_text

    if _gateway_surface_passes_raw_text(getattr(source, "platform", None)):
        return text
    return without_provider_text(text, result)


def present_reply(source: Any, result: dict, text: str) -> tuple[str, str]:
    """What ``source`` (the author this reply answers) is shown for ``text``: ``(words, media)``.

    The one presenter every egress of a turn's final text uses (stream finish, its reconcile, the queued
    first reply, final shaping), so each compares and sends the same displayed text. ``media`` is the
    exact attachment-tag suffix the runner auto-appended (``auto_media_suffix``, recorded at append
    time): it is split off by that provenance before classifying, so a runtime notice stays one under
    an attachment, and kept so the files are still delivered. A bot gets no runtime copy (a failed
    turn's attachments are dropped too, as on every failed turn); a human gets the localized empty-turn
    notice. The agent result is never changed.
    """
    media = str(result.get("auto_media_suffix") or "")
    if media and text.endswith(media):
        text = text[: -len(media)]
    else:
        media = ""
    if runtime_copy_withheld(source, result, text):
        return "", "" if result.get("failed") else media
    text = without_provider_text_in_chat(source, result, text)
    if media:
        from gateway.response_filters import is_intentional_silence_agent_result

        # The files are the reply when the only words are a bare silence marker;
        # a marker the model wrote beside its own tags carries no suffix and is left as authored.
        if is_intentional_silence_agent_result(result, text):
            return "", media
    if text and automatic_notices_allowed(source):
        text = present_empty_turn(result, text)
    return text, media


def reply_for_author(source: Any, result: dict, text: str) -> str:
    """``present_reply`` joined back into one outbound text (attachment tags alone when no words)."""
    words, media = present_reply(source, result, text)
    return words + media if words else media.lstrip("\n")


def present_empty_turn(agent_result: dict, response: str) -> str:
    """Chat notice for a turn that ended without a final answer; any other text passes through.

    An exhausted terminal (``is_exhausted_empty_terminal``) says the model gave no *final* reply:
    earlier commentary may already be on screen. The agent result is untouched because cron, memory
    and API status match on its canonical text.
    """
    from agent.i18n import t

    exhausted = is_exhausted_empty_terminal(agent_result, response)
    if not exhausted and response != "(empty)":
        return response
    key = "gateway.errors.empty_response_final" if exhausted else "explainer.empty_response"
    model = str(agent_result.get("model") or "").strip() or t("gateway.errors.empty_response_model_label")
    return t("gateway.shared.warn_passthrough", error=t(key, model=model))
