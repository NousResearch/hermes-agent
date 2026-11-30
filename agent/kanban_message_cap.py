"""Hard message ceiling for dispatched kanban worker conversations.

A kanban turn loop is bounded by ``max_iterations`` (API iterations), not by the size of
the conversation. One iteration budget can still grow a worker transcript to hundreds of
messages: three cards that looped to 320-382 messages on 2026-11-26 burned 92.3M cached
tokens and $6.14. This module owns the ceiling and its handoff text:

* :func:`configured_max_worker_messages` reads ``kanban.max_worker_messages``
  (default 150; ``0``, a negative number, ``null`` or an off word disables it). The
  ``HERMES_KANBAN_MAX_MESSAGES`` env var overrides config for fixtures and tests.
* :func:`reached_message_cap` is the loop guard (``begin_iteration``): it answers the cap
  only for a dispatcher-owned worker whose transcript has reached it, so interactive,
  CLI, cron and gateway chat sessions are unaffected.
* :func:`halted_on_message_cap` is the worker owner's detection on the settled result.
* :func:`build_cap_note` / :func:`last_activity` produce the handoff text the owner
  writes to the card comment and ``<workspace>/.kanban-state.md``.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from hermes_cli.config import load_config

logger = logging.getLogger(__name__)

DEFAULT_MAX_WORKER_MESSAGES = 150

#: Fixture/test override; wins over config so an offline test can use a 3-message cap.
ENV_VAR = "HERMES_KANBAN_MAX_MESSAGES"

#: ``turn_exit_reason`` a loop halt on the cap stamps, and the owner detects.
KANBAN_MESSAGE_CAP_EXIT_REASON = "kanban_worker_message_cap"

_OFF_VALUES = frozenset({"0", "false", "no", "off"})


def _cap_from_value(raw: Any) -> int:
    """Parse one configured value into a cap; ``0`` means disabled.

    ``None`` (an explicit YAML null), an off word and any value ``<= 0`` disable the
    cap. A value that cannot be parsed is not a silent disable: warn and keep the
    default so a typo never removes the guard.
    """
    if raw is None:
        return 0
    if isinstance(raw, bool):
        logger.warning("Invalid kanban.max_worker_messages %r; using %s", raw, DEFAULT_MAX_WORKER_MESSAGES)
        return DEFAULT_MAX_WORKER_MESSAGES
    text = str(raw).strip().lower()
    if text in _OFF_VALUES:
        return 0
    try:
        value = int(text)
    except (TypeError, ValueError):
        logger.warning("Invalid kanban.max_worker_messages %r; using %s", raw, DEFAULT_MAX_WORKER_MESSAGES)
        return DEFAULT_MAX_WORKER_MESSAGES
    return max(0, value)


def configured_max_worker_messages(config: Optional[dict] = None) -> int:
    """The worker conversation cap; ``0`` when disabled.

    Env (fixtures) wins over ``kanban.max_worker_messages``, which wins over
    :data:`DEFAULT_MAX_WORKER_MESSAGES`. The config loader is the same one the spend
    gates use; an unreadable config keeps the default rather than removing the guard.
    """
    override = (os.environ.get(ENV_VAR) or "").strip()
    if override:
        return _cap_from_value(override)
    if config is None:
        try:
            config = load_config()
        except Exception:
            logger.warning("could not read kanban.max_worker_messages; using %s",
                           DEFAULT_MAX_WORKER_MESSAGES, exc_info=True)
            return DEFAULT_MAX_WORKER_MESSAGES
    kanban = config.get("kanban") if isinstance(config, dict) else None
    raw = kanban.get("max_worker_messages", DEFAULT_MAX_WORKER_MESSAGES) if isinstance(kanban, dict) else DEFAULT_MAX_WORKER_MESSAGES
    return _cap_from_value(raw)


def reached_message_cap(messages: Any) -> Optional[int]:
    """The cap when this dispatcher-owned worker conversation has reached it, else ``None``.

    Worker identity is :func:`agent.delegation_context.owned_kanban_task`, the single
    predicate every ``HERMES_KANBAN_*`` behavior gate uses: in-process delegate children
    and cron runs inside a worker inherit the env pin but own no board task, so they are
    not capped here.
    """
    from agent.delegation_context import owned_kanban_task

    if not owned_kanban_task():
        return None
    cap = configured_max_worker_messages()
    if cap <= 0:
        return None
    try:
        count = len(messages or ())
    except TypeError:
        return None
    return cap if count >= cap else None


def halted_on_message_cap(result: Any, agent: Any = None) -> bool:
    """True when this settled turn halted on the worker message cap.

    The result's ``turn_exit_reason`` is the durable carrier; the agent flag is the
    in-process twin stamped by the loop, kept as a fallback for a finalizer path that
    reshapes the reason.
    """
    if getattr(agent, "_kanban_message_cap_hit", False) is True:
        return True
    return (
        isinstance(result, dict)
        and str(result.get("turn_exit_reason") or "") == KANBAN_MESSAGE_CAP_EXIT_REASON
    )


def _tool_call_name(tool_call: Any) -> str:
    if isinstance(tool_call, dict):
        function = tool_call.get("function")
        if isinstance(function, dict):
            return str(function.get("name") or "tool")
        return str(tool_call.get("name") or "tool")
    function = getattr(tool_call, "function", None)
    return str(getattr(function, "name", "") or getattr(tool_call, "name", "") or "tool")


def last_activity(messages: Any) -> str:
    """A one-line description of the newest step: the last tool result or tool call.

    The handoff note needs to point the next attempt (or a human) at the exact place the
    capped worker stopped, not just at the message count.
    """
    rows: list[Any] = list(messages or ())
    for index in range(len(rows) - 1, -1, -1):
        message: Any = rows[index]
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            return f"message {index + 1}: tool `{message.get('name') or 'tool'}` returned"
        tool_calls = message.get("tool_calls")
        if message.get("role") == "assistant" and isinstance(tool_calls, (list, tuple)) and tool_calls:
            names = ", ".join(f"`{_tool_call_name(tc)}`" for tc in tool_calls)
            return f"message {index + 1}: model called {names or 'a tool'}"
        if message.get("role") == "assistant" and str(message.get("content") or "").strip():
            return f"message {index + 1}: model text"
    return "no assistant or tool activity recorded"


def build_cap_note(*, count: int, cap: int, messages: Any) -> str:
    """The handoff block written to both the card comment and ``.kanban-state.md``."""
    return "\n".join((
        f"- message cap: {count} messages at halt (limit {cap}, kanban.max_worker_messages)",
        f"- last step: {last_activity(messages)}",
        "- paused: the worker reached its message cap, halted before the next provider call, "
        "and the card was parked blocked with block_kind needs_input. No auto-retry was scheduled.",
        "- next: continue from the last verified step, or split the card if the work cannot "
        "fit in the cap.",
    ))


__all__ = [
    "DEFAULT_MAX_WORKER_MESSAGES",
    "ENV_VAR",
    "KANBAN_MESSAGE_CAP_EXIT_REASON",
    "build_cap_note",
    "configured_max_worker_messages",
    "halted_on_message_cap",
    "last_activity",
    "reached_message_cap",
]
