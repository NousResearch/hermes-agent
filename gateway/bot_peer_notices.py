"""What the runtime itself may send to the author of an inbound message (#137027).

A bot peer reads every message in its chat as a new inbound turn, so a runtime-written notice (busy
ack, redirect, status, progress, warnings, failure copy, delegation failures) sent to it starts a
turn there, whose reply starts one here. The model's own reply is the only thing a bot peer gets.
A webhook turn that replies as a GitHub comment follows the same rule: retry notices and raw provider
errors (hostnames, account names, request IDs) would be published on the PR.
Every automatic-notice egress asks ``automatic_notices_allowed``; none re-derives the rule.
"""

from __future__ import annotations

from typing import Any

from agent.i18n import t


def automatic_notices_allowed(source: Any) -> bool:
    """False when the message came from a known bot (``SessionSource.is_bot``, a bool: the platform's
    bot flag or the adapter's ``bot_users`` opt-in), or when the running turn replies on GitHub.
    Anything but a real ``True`` is not a known bot."""
    from gateway.session_context import turn_replies_on_github
    return getattr(source, "is_bot", False) is not True and not turn_replies_on_github()


def public_failure_notice(event: Any = None) -> str:
    """The one line a failed turn posts on GitHub, so its author is not left waiting for a review;
    ``""`` for every other turn. The cause stays in the gateway log."""
    from gateway.session_context import turn_replies_on_github
    return t("gateway.errors.public_run_failed") if turn_replies_on_github(event) else ""


def without_runtime_text(source: Any, agent_result: dict, response: str) -> str:
    """*response* unless the runtime, not the model, wrote it for a reader who may only get the model's
    words: a bot peer then gets nothing (it would answer the copy, #137027), a PR one neutral line."""
    if automatic_notices_allowed(source):
        return response
    public = public_failure_notice()
    keys = ("failed", "interrupted", "compression_deferred", "proxy_error") if public else ("failed",)
    return public if response == "(empty)" or any(agent_result.get(key) for key in keys) else response
