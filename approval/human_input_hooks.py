"""Plugin observers for every point where the agent blocks waiting on a human (#132333).

``on_human_input_request`` fires right before a prompt is shown (sudo password, clarify question,
dangerous-command approval) and ``on_human_input_resolved`` fires exactly once when the wait ends,
with the same ``request_id`` and an ``outcome``. Observers only: return values are ignored and a
failing plugin never affects the prompt. Payloads never carry what the human typed (password,
answers), and ``prompt`` is force-redacted (with hidden characters shown) so credentials in a command never reach a plugin.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import uuid
from dataclasses import dataclass

from terminal_backends.terminal_scope import bound_terminal_task

logger = logging.getLogger(__name__)


@dataclass
class HumanInputRequest:
    """Handle yielded by :func:`human_input_request`; set ``outcome`` before the block exits."""

    request_id: str
    outcome: str = ""


def _redacted(text: str, *, is_command: bool = False) -> str:
    try:
        from agent.redact import redact_approval_display
        return redact_approval_display(text, force=True, is_command=is_command)
    except Exception:
        logger.debug("human-input hook prompt redaction failed", exc_info=True)
        return ""  # never fall back to the raw text


def _identity() -> dict:
    try:
        from gateway.session_context import get_session_env
        from approval import context as approval_context
        session_id = approval_context._approval_session_id.get() or get_session_env("HERMES_SESSION_ID")
        platform = (os.getenv("HERMES_PLATFORM") or get_session_env("HERMES_SESSION_PLATFORM")
                    or get_session_env("HERMES_SESSION_SOURCE") or "cli")
        return {"session_id": session_id, "session_key": approval_context.get_current_session_key(default=""),
                "platform": platform}
    except Exception:  # a broken lookup must not take the human prompt down with it
        logger.debug("human-input hook identity lookup failed", exc_info=True)
        return {"session_id": "", "session_key": "", "platform": ""}


def _fire(hook_name: str, payload: dict) -> None:
    try:
        from hermes_cli.lifecycle import invoke_hook
        invoke_hook(hook_name, **payload)
    except Exception:  # observability must never break a human prompt
        logger.debug("%s dispatch failed", hook_name, exc_info=True)


@dataclass(frozen=True)
class ClarifyQuestion:
    """One clarify question as the surface shows it; observers get it force-redacted."""

    id: str
    question: str
    choices: tuple[str, ...]
    multi_select: bool

    def view(self) -> dict[str, object]:
        return {"id": self.id, "question": _redacted(self.question),
                "choices": [_redacted(choice) for choice in self.choices], "multi_select": self.multi_select}


def _browser_held_open() -> contextlib.AbstractContextManager[None]:
    """Hold the asking turn's browser out of the idle reaper: an unanswered prompt is not idle. The browser code is
    looked up, never imported: until it is loaded there is no browser to hold."""
    lifecycle = sys.modules.get("browser.session_lifecycle")
    task_id = bound_terminal_task()
    if lifecycle is None or not task_id:
        return contextlib.nullcontext()
    return lifecycle.pin_session_activity(task_id)


@contextlib.contextmanager
def human_input_request(kind: str, *, prompt: str = "", session_key: str | None = None,
                        questions: tuple[ClarifyQuestion, ...] = (), **extra):
    """Fire the request hook, run the block (the human wait) with the turn's browser held open, then fire the
    resolved hook.
    An exception escaping the block, or a block that never sets ``outcome``, resolves as ``error``."""
    payload = {"kind": kind, "request_id": uuid.uuid4().hex, **_identity(), "prompt": _redacted(prompt, is_command=kind == "sudo"), **extra}
    if questions:
        payload["questions"] = [question.view() for question in questions]
    if session_key is not None:
        payload["session_key"] = session_key
    request = HumanInputRequest(payload["request_id"])
    _fire("on_human_input_request", payload)
    try:
        with _browser_held_open():
            yield request
    finally:
        _fire("on_human_input_resolved", {**payload, "outcome": str(request.outcome or "error")})
