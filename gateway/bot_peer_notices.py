"""What the runtime itself may send to the author of an inbound message (#137027).

A bot peer reads every message in its chat as a new inbound turn, so a runtime-written notice (busy
ack, redirect, status, progress, warnings, failure copy, delegation failures) sent to it starts a
turn there, whose reply starts one here. The model's own reply is the only thing a bot peer gets.
A webhook turn that replies as a GitHub comment follows the same rule: retry notices and raw provider
errors (hostnames, account names, request IDs) would be published on the PR.
Every automatic-notice egress asks ``automatic_notices_allowed``; none re-derives the rule.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Optional

from agent.i18n import t
from gateway.session_context import turn_replies_on_github

logger = logging.getLogger(__name__)


def automatic_notices_allowed(source: Any) -> bool:
    """False when the message came from a known bot (``SessionSource.is_bot``, a bool: the platform's
    bot flag or the adapter's ``bot_users`` opt-in), or when the running turn replies on GitHub.
    Anything but a real ``True`` is not a known bot."""
    return getattr(source, "is_bot", False) is not True and not turn_replies_on_github()


def public_failure_notice(event: Any = None) -> str:
    """The one line a failed turn posts on GitHub, so its author is not left waiting for a review;
    ``""`` for every other turn. The cause stays in the gateway log."""
    return t("gateway.errors.public_run_failed") if turn_replies_on_github(event) else ""


def mark_public_followup(event: Any, adapter: Any) -> None:
    """A follow-on turn (background completion, goal, heartbeat) names no destination, but its reply goes
    where the chat's signed delivery went: record a GitHub one so the turn is held to the same rule."""
    if (event.source.platform.value == "webhook" and event.webhook_delivery_platforms() is None
            and adapter is not None and adapter.replies_on_github(event.source.chat_id)):
        event.set_webhook_delivery_platforms("github_comment")


async def public_error_reply(error_copy: Awaitable[Optional[str]]) -> Optional[str]:
    """The reply to a turn that raised: *error_copy*, or the neutral line on a public PR."""
    reply = await error_copy
    return public_failure_notice() or reply


class ProxyStreamEnding:
    """Whether, and why, a proxied chat stream says its turn failed."""

    def __init__(self) -> None:
        self.cause = ""
        self.pieces, self.from_hermes = 0, False
        self.answer_prefix: int | None = None

    def note(self, frame: dict, content: Any) -> None:
        """Read one stream frame. A length stop also carries an ``error``, but its text is the reply."""
        self.pieces += bool(content)
        choices, error = frame.get("choices"), frame.get("error")
        finish = choices[0].get("finish_reason") if choices else "error" if error else None
        extra = frame.get("hermes")
        prefix = extra.get("answer_prefix_chars") if isinstance(extra, dict) else None
        if type(prefix) is int and prefix >= 0:
            self.answer_prefix = prefix
        if finish in ("error", "cancelled") or (finish == "length" and self.answer_prefix == 0):
            message = error.get("message") if isinstance(error, dict) else error
            self.cause = str(message or f"no details sent (finish_reason={finish})")
            self.from_hermes = "hermes" in frame and not (isinstance(extra, dict) and extra.get("content_streamed") is True)

    def settle(self, text: str, cut_off: str, proxy: str) -> dict[str, Any]:
        """Log the cause for the operator and return the turn result's ``proxy_error`` and, when the stream
        failed or was ``cut_off``, the model's ``answer_text``. A remote Hermes that failed before it streamed
        anything sends its own failure copy as one content frame: that is not an answer."""
        if self.cause:
            logger.warning("Proxy stream from %s ended in an error: %s", proxy, self.cause[:500])
            if self.answer_prefix is not None:
                return {"proxy_error": True, "answer_text": text[:self.answer_prefix]}
        runtime_text = bool(self.cause) and (self.cause in text or (self.from_hermes and self.pieces == 1))
        kept = {"answer_text": text} if (self.cause or cut_off) and not runtime_text else {}
        return {"proxy_error": bool(self.cause) or not text, **kept}


def reply_author(event: Any) -> Any:
    """The source a turn's reply answers: a queued chain's last sender when the runner recorded one
    (``MessageEvent._reply_author``), else the event's own."""
    return getattr(event, "_reply_author", None) or event.source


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


def _public_runtime_copy(result: dict, text: str) -> bool:
    """Whether a GitHub reply's ``text`` is the runtime's, by the turn's one outcome (``classify_turn_outcome``):
    also a cut-off turn's own explanation. Answer text the model wrote before the cut-off, and its summary at
    the iteration limit, stay the reply. The named flags mark runtime text whatever the outcome."""
    from agent.turn_failure_copy import classify_turn_outcome, kept_answer_text

    outcome = classify_turn_outcome(result)
    return (outcome == "interrupted" or outcome == "unfinished" and not kept_answer_text(result)
            or result.get("answer_kept") is False
            or any(result.get(key) for key in ("failed", "compression_deferred", "proxy_error", "runtime_reply"))
            or text == "(empty)" or is_exhausted_empty_terminal(result, text) or _is_missing_summary(text))


def _is_missing_summary(text: str) -> bool:
    """The iteration limit's own copy, sent when the model gave no summary; the turn is not marked failed."""
    from agent.chat_completion_helpers import _EMPTY_SUMMARY_RESPONSE
    from agent.turn_failure_copy import site_copy

    before, after = site_copy("max_iterations_no_summary", limit="\0").split("\0")
    return text == _EMPTY_SUMMARY_RESPONSE or (text.startswith(before) and text.endswith(after))


def present_reply(source: Any, result: dict, text: str) -> tuple[str, str]:
    """What ``source`` (the author this reply answers) is shown for ``text``: ``(words, media)``.

    The one presenter every egress of a turn's final text uses (stream finish, its reconcile, the queued
    first reply, final shaping), so each compares and sends the same displayed text. ``media`` is the
    exact attachment-tag suffix the runner auto-appended (``auto_media_suffix``, recorded at append
    time): it is split off by that provenance before classifying, so a runtime notice stays one under
    an attachment, and kept so the files are still delivered. A bot gets no runtime copy (a failed
    turn's attachments are dropped too, as on every failed turn), a GitHub PR one neutral line instead,
    after what the model wrote before the run failed (``answer_text``); a human
    gets the localized empty-turn notice. The agent result is never changed.
    """
    media = str(result.get("auto_media_suffix") or "")
    if media and text.endswith(media):
        text = text[: -len(media)]
    else:
        media = ""
    if text.strip() and (public := public_failure_notice()):
        from agent.turn_failure_copy import without_stream_notices
        if written := without_stream_notices(str(result.get("answer_text") or "").strip()):
            return f"{written}\n\n{public}", ""
        text = without_stream_notices(text)
        return (public, "") if not text or _public_runtime_copy(result, text) else (text, media)
    if runtime_copy_withheld(source, result, text):
        return "", "" if result.get("failed") else media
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
    exhausted = is_exhausted_empty_terminal(agent_result, response)
    if not exhausted and response != "(empty)":
        return response
    key = "gateway.errors.empty_response_final" if exhausted else "explainer.empty_response"
    model = str(agent_result.get("model") or "").strip() or t("gateway.errors.empty_response_model_label")
    return t("gateway.shared.warn_passthrough", error=t(key, model=model))
