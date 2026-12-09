"""Content-free outcome of one logical turn, independent of assistant prose."""
from __future__ import annotations

import logging
import uuid
from typing import Any, Literal, TypedDict

logger = logging.getLogger(__name__)
TURN_OUTCOME_METADATA = "turn_outcome"

_INTERRUPT_REASONS = {
    "explicit stop requested": "user_stop",
    "user sent a new message": "user_message",
    "user interrupt": "user_interrupt",
}
_EXIT_REASONS = {
    "all_retries_exhausted_no_response": "provider_error",
    "max_iterations_reached": "iteration_limit",
    "budget_exhausted": "iteration_limit",
    "context_compression_exhausted": "context_limit",
    "context_compression_timeout": "context_limit",
    "ollama_runtime_context_too_small": "context_limit",
    "session_persistence_failed": "session_persistence_failed",
    "repeated_outer_errors": "runtime_error",
    "local_processing_error": "runtime_error",
    "error_near_max_iterations": "runtime_error",
    "interpreter_shutdown": "runtime_error",
}
_FAILURE_REASONS = {
    "provider_error": "provider_error",
    "rate_limit": "provider_error",
    "context_overflow": "context_limit",
    "session_persistence_failed": "session_persistence_failed",
}


class TerminalTurn(TypedDict):
    id: str
    status: Literal["complete", "interrupted", "error"]
    reason: str


def new_turn_id(session_id: str, task_id: str) -> str:
    return f"{session_id or 'session'}:{task_id}:{uuid.uuid4().hex[:8]}"


def interruption_reason(agent: Any) -> str:
    """Read the initiating cause before the agent clears its interrupt."""
    reason = getattr(agent, "_tool_interrupt_reason", None)
    return _INTERRUPT_REASONS.get(reason, "system_interrupt") if isinstance(reason, str) and reason else "unknown"


def terminal_turn(result: dict, turn_id: str) -> TerminalTurn:
    """Classify from lifecycle flags and bounded reasons, never from the reply text."""
    exit_code = str(result.get("turn_exit_reason") or "").partition("(")[0]
    if exit_code == "guardrail_halt":
        return {"id": turn_id, "status": "error", "reason": "guardrail_halt"}
    if result.get("interrupted"):
        reason = result.get("interruption_reason")
        if not reason:
            reason = "system_interrupt" if exit_code == "interrupted_by_system" else "unknown"
        return {"id": turn_id, "status": "interrupted", "reason": reason}
    if result.get("failed") or result.get("error"):
        failure = str(result.get("failure_reason") or "").partition(":")[0]
        return {
            "id": turn_id,
            "status": "error",
            "reason": _EXIT_REASONS.get(exit_code) or _FAILURE_REASONS.get(failure, "unknown"),
        }
    return {"id": turn_id, "status": "complete", "reason": "completed"}


def interrupted_boundary() -> dict[str, str]:
    """Keep the provider's tool/user alternation without inventing assistant prose."""
    from agent.agent_runtime_helpers_placeholders import hidden_interrupt_placeholder_row

    return hidden_interrupt_placeholder_row()


def persist_terminal_turn(
    db: Any, session_id: str, row_id: int, outcome: TerminalTurn,
) -> TerminalTurn | None:
    if db is not None and session_id and type(row_id) is int:
        try:
            return db.set_turn_outcome(session_id, row_id, outcome)
        except Exception:
            logger.warning("Failed to persist terminal turn %s", outcome["id"], exc_info=True)
    return None


def terminal_row(result: dict, *, row_ids: set[int] | None = None) -> int | None:
    """Select the last display row from a proven boundary or a receipt for this turn."""
    from agent.context_compressor import _DB_PERSISTED_MARKER

    messages, start = result.get("messages"), result.get("current_turn_user_idx")
    if not isinstance(messages, list):
        return None
    if row_ids is None:
        if type(start) is not int or not 0 <= start < len(messages):
            return None
        messages = messages[start:]
    for row in reversed(messages):
        if not isinstance(row, dict) or row.get("display_kind") == "hidden":
            continue
        row_id = row.get("_row_id")
        if (row.get(_DB_PERSISTED_MARKER) and type(row_id) is int
                and (row_ids is None or row_id in row_ids)):
            return row_id
    return None


def report_terminal_turn(agent: Any, outcome: TerminalTurn, exit_reason: Any = None) -> None:
    from agent.turn_finalizer import _invoke_hook_safely

    _invoke_hook_safely(
        "on_turn_terminal", logger, session_id=getattr(agent, "session_id", None),
        turn_id=outcome["id"], outcome=outcome, turn_exit_reason=exit_reason,
        platform=getattr(agent, "platform", None),
    )


def settle_terminal_turn(agent: Any, result: Any, turn_id: str) -> None:
    """Stamp the same outcome for history, transports, and lifecycle subscribers."""
    if not isinstance(result, dict) or not turn_id:
        return
    if getattr(agent, "_persist_disabled", False):
        return
    outcome = terminal_turn(result, turn_id)
    if (row_id := terminal_row(result)) is not None:
        from agent.agent_init_session import agent_interface
        store = agent_interface(agent)
        if committed := persist_terminal_turn(store.messages if store is not None else None,
                                               getattr(agent, "session_id", ""), row_id, outcome):
            outcome = committed
            result["terminal_row_id"] = row_id
    result["terminal"] = outcome
    report_terminal_turn(agent, outcome, result.get("turn_exit_reason"))
