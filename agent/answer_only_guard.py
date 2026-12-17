"""Execution-layer enforcement for answer-only recovery continuations (D4).

Preventing repeat side effects during automatic continuation is enforced in Hermes's execution
layer — never by prompt instructions alone:
- API request assembly omits tool definitions (`tools_for_api = []`) while the scope is active.
- `run_tool_round` refuses any model-emitted tool call before persistence or dispatch.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

_answer_only_reason: ContextVar[str | None] = ContextVar("answer_only_continuation", default=None)


@contextmanager
def answer_only_continuation_scope(*, reason: str = "verified_post_tool_answer_only") -> Iterator[None]:
    """Bind the current execution context to answer-only continuation (zero tool execution)."""
    token = _answer_only_reason.set(reason or "verified_post_tool_answer_only")
    try:
        yield
    finally:
        _answer_only_reason.reset(token)


def is_answer_only_continuation(agent: Any = None) -> bool:
    """True when the active context or *agent* is restricted to answer-only continuation."""
    if _answer_only_reason.get() is not None:
        return True
    return bool(agent is not None and getattr(agent, "_answer_only_continuation", False))


def answer_only_refusal_notice(tool_names: str) -> str:
    """Plain-language pause message returned when an answer-only continuation tries to invoke a tool."""
    label = tool_names.strip() or "an action"
    return (
        "Automatic recovery continuation paused because it is restricted to answering from "
        f"already-verified results and refused a new action ({label}). "
        "Inspect the current state before continuing."
    )


def effective_api_tools(agent: Any, tools_for_api: Any) -> Any:
    """Return ``[]`` during answer-only continuation, else *tools_for_api* (or ``agent.tools``)."""
    if is_answer_only_continuation(agent):
        return []
    return agent.tools if tools_for_api is None else tools_for_api


def refuse_answer_only_tool_round(agent: Any, assistant_message: Any, logger: Any) -> str | None:
    """If answer-only continuation is active, log/emit refusal and return the notice; else None."""
    if not is_answer_only_continuation(agent):
        return None
    refused_names = ", ".join(
        getattr(getattr(tc, "function", None), "name", None) or "unknown"
        for tc in (getattr(assistant_message, "tool_calls", None) or ())
    )
    logger.warning(
        "Refused tool call(s) [%s] during answer-only recovery continuation (session=%s)",
        refused_names,
        getattr(agent, "session_id", None) or "none",
    )
    emit = getattr(agent, "_emit_diagnostic_status", None)
    if callable(emit):
        emit(f"⛔ Recovery continuation is answer-only; refused action: {refused_names or 'unknown'}")
    return answer_only_refusal_notice(refused_names)
