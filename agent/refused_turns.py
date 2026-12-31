"""``agent.drop_refused_turns``: whether a provider safety refusal leaves the model context.

On (the default), a ``content_policy_blocked`` turn is taken out of the model context: the agent hands
back the pre-refusal history and every durable owner (gateway, managed worker, CLI, ACP, tui_gateway)
rewinds the turn, keeping the user's message on screen as the greyed ``content_refused`` notice
(#149708). Off, the agent persists the refused turn, returns the full history and stamps
``refused_turn_kept`` on the result, so every owner skips its rewind; the user removes the turn with
``/undo`` if later messages keep getting refused.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any


def should_drop_refused_turn(result: Any) -> bool:
    """A refused turn its owner must take out of the model context (not one the agent kept)."""
    return (isinstance(result, dict) and result.get("failure_reason") == "content_policy_blocked"
            and not result.get("refused_turn_kept"))


def config_drops_refused_turns() -> bool:
    """``agent.drop_refused_turns`` for an owner with no agent result to read (an escaped exception).
    Unreadable config keeps the default."""
    try:
        from hermes_cli.config import load_config_readonly

        section = load_config_readonly().get("agent")
        return not isinstance(section, dict) or bool(section.get("drop_refused_turns", True))
    except Exception:  # health: allow BLE001 -- config trouble must never change refusal handling
        return True


def content_policy_next_steps(agent: Any) -> str:
    """Refusal recovery hint matching the agent's ``agent.drop_refused_turns`` setting."""
    from agent.turn_failure_copy import CONTENT_POLICY_KEPT_NEXT_STEPS, CONTENT_POLICY_NEXT_STEPS

    return CONTENT_POLICY_NEXT_STEPS if getattr(agent, "_drop_refused_turns", True) else CONTENT_POLICY_KEPT_NEXT_STEPS


def finish_content_policy_refusal(
    agent: Any, *, messages: list[dict[str, Any]], conversation_history: Any,
    current_turn_user_idx: Any, api_call_count: int, label: str, summary: str,
    error_detail: str, flush_usage: bool = False,
) -> dict[str, Any]:
    """Terminal ``content_policy_blocked`` result honoring ``agent.drop_refused_turns``.

    On (default): do not persist the refused turn, optionally flush token usage, and return the
    clean pre-refusal history plus the durable boundary row so the owner drops the exact turn.
    Off: persist the refused turn and return the full history stamped ``refused_turn_kept``.
    """
    from agent.conversation_loop import _content_policy_blocked_result
    from agent.turn_failure_copy import content_policy_copy

    keep_turn = not getattr(agent, "_drop_refused_turns", True)
    final_response = "⚠️ " + content_policy_copy(label=label, summary=summary, kept=keep_turn)
    if keep_turn:
        agent._persist_session(messages, conversation_history)
        return _content_policy_blocked_result(
            messages, api_call_count, final_response=final_response,
            error_detail=error_detail, kept=True,
        )
    if flush_usage and (_db := getattr(agent, "_session_db", None)) is not None:
        from agent.agent_init_session import agent_interface
        _store = agent_interface(agent)
        with suppress(Exception):
            _store.usage.flush_usage() if _store is not None else _db.flush_token_counts()
    from agent.turn_context import history_before_current_turn, refused_turn_boundary_row_id
    clean_history = history_before_current_turn(messages, current_turn_user_idx, conversation_history, agent=agent)
    return _content_policy_blocked_result(
        clean_history, api_call_count, final_response=final_response, error_detail=error_detail,
        boundary_row_id=refused_turn_boundary_row_id(messages, current_turn_user_idx, agent=agent),
    )
