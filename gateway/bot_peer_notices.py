"""What the runtime itself may send to the author of an inbound message (#137027).

A bot peer reads every message in its chat as a new inbound turn, so a runtime-written notice (busy
ack, redirect, status, progress, warnings, failure copy, delegation failures) sent to it starts a
turn there, whose reply starts one here. The model's own reply is the only thing a bot peer gets.
A webhook turn that replies as a GitHub comment follows the same rule: retry notices and raw provider
errors (hostnames, account names, request IDs) would be published on the PR.
Every automatic-notice egress asks ``automatic_notices_allowed``; none re-derives the rule.
"""

from __future__ import annotations

from typing import Any, Awaitable, Optional

from agent.i18n import t
from gateway.session_context import turn_replies_on_github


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


def without_runtime_text(source: Any, agent_result: dict, response: str) -> str:
    """*response* unless the runtime, not the model, wrote it for a reader who may only get the model's
    words: a bot peer then gets nothing (it would answer the copy, #137027), a PR one neutral line."""
    if automatic_notices_allowed(source):
        return response
    public = public_failure_notice()
    keys = ("failed", "partial", "interrupted", "compression_deferred", "proxy_error") if public else ("failed",)
    blank = bool(public) and not response.strip() and not agent_result.get("already_sent")
    return public if blank or response == "(empty)" or any(agent_result.get(key) for key in keys) else response
