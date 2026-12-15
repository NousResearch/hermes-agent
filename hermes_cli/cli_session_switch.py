"""Session-switch plumbing shared by /resume, /sessions and /branch.

The switch itself lives in ``cli_commands_mixin``; the handoff it needs sits here: end the row
being left, then repoint an already-built agent.
"""
from __future__ import annotations

from contextlib import suppress


def _end_current_session(cli, reason: str) -> None:
    """Flush un-persisted messages, then end the current session row with ``reason``.
    Best-effort on both steps (the switch proceeds even if the DB write fails)."""
    if cli.agent:
        with suppress(Exception):
            cli.agent._flush_messages_to_session_db(
                cli.conversation_history, conversation_history=cli.conversation_history)
    with suppress(Exception):
        cli._session_db.end_session(cli.session_id, reason)


def _sync_agent_to_session(cli, session_id: str, *, parent_session_id: str, reason: str) -> None:
    """Point an already-built agent at ``session_id`` after a /resume or /branch switch: reset
    per-session state, re-anchor the DB flush index, and notify memory providers with
    reset=False (their state stays valid and just targets the new id; parent keeps lineage)."""
    if not cli.agent:
        return
    # Leaving a chat is not ending it: keep its prepared summary for when the user comes back. Saved while
    # the compressor is still bound to the chat being left (reset_session_state rebinds it).
    from agent.prepared_compaction import save_for_agent
    save_for_agent(cli.agent)
    # A branch copies the transcript and prompt, so it keeps the rules they loaded (/context, nested hints).
    from agent.context_file_sources import carry_loaded_context_sources
    keep_loaded_rules = carry_loaded_context_sources(cli.agent) if reason == "branch" else None
    cli.agent.session_id = session_id
    cli.agent.reset_session_state()
    if keep_loaded_rules is not None:
        keep_loaded_rules(cli.agent)
    if hasattr(cli.agent, "_last_flushed_db_idx"):
        cli.agent._last_flushed_db_idx = len(cli.conversation_history)
    if hasattr(cli.agent, "_todo_store"):
        with suppress(Exception):
            from tools.todo_tool import TodoStore
            cli.agent._todo_store = TodoStore()
    if hasattr(cli.agent, "_invalidate_system_prompt"):
        cli.agent._invalidate_system_prompt()
    with suppress(Exception):
        _mm = getattr(cli.agent, "_memory_manager", None)
        # reset=False: provider state follows the new id; parent_session_id keeps lineage (#6672).
        if _mm is not None:
            _mm.on_session_switch(
                session_id, parent_session_id=parent_session_id or "", reset=False, reason=reason)
