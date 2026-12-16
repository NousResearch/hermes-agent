"""Adopt an operator's prompt refresh request on a continuing session's next turn.

A continuing session replays its stored system prompt verbatim so the provider prefix cache stays
warm, which also means SOUL.md, skills and project-context edits never reach it before ``/new``.
``hermes sessions refresh-prompts`` records a refresh epoch in the profile's state.db. At the start
of the session's next turn this module compares that epoch with the one stamped when the session's
prompt was built (``model_config``) and, when the prompt is older, rebuilds it once through the
normal builder: history, session id and the tools[] pin are kept, ``on_session_start`` does not
fire, and the new bytes plus the epoch are persisted so every later turn restores them verbatim.
One prefix-cache break per request.

No request recorded means the stored prompt is reused exactly as before: the only extra work is
one ``state_meta`` point read. Nothing watches files and nothing changes mid-turn.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# model_config key: the refresh epoch the session's stored prompt already satisfies.
SESSION_EPOCH_KEY = "prompt_refresh_epoch"
PLUGIN_SECTIONS_DIGEST_KEY = "plugin_sections_digest"


def requested_epoch(agent: Any) -> int:
    """Newest refresh epoch recorded for the agent's session; 0 without a request (or a store that
    keeps none, such as a managed worker's facade)."""
    from agent.agent_init_session import agent_interface

    store = agent_interface(agent)
    reader = (store.sessions.prompt_refresh_epoch if store is not None
              else getattr(getattr(agent, "_session_db", None), "prompt_refresh_epoch", None))
    session_id = getattr(agent, "session_id", None)
    if reader is None or not session_id:
        return 0
    try:
        epoch = reader(session_id)
    except Exception:
        logger.warning("Prompt refresh epoch read failed (session=%s); reusing the stored prompt.",
                       session_id, exc_info=True)
        return 0
    return epoch if isinstance(epoch, int) else 0


def _applied_epoch(session_row: Any) -> int:
    from persistence.conversation.sessions import parse_model_config

    value = parse_model_config((session_row or {}).get("model_config")).get(SESSION_EPOCH_KEY)
    return value if isinstance(value, int) else 0


def stored_prompt_refresh_epoch(agent: Any, session_row: Any) -> int:
    """The epoch to rebuild the stored prompt at, or 0 when the stored prompt is current."""
    epoch = requested_epoch(agent)
    if epoch and _applied_epoch(session_row) < epoch:
        return epoch
    agent._prompt_refresh_epoch = epoch
    return 0


def stamp_prompt_epoch(agent: Any, epoch: int) -> None:
    """Record that the agent's freshly built prompt satisfies ``epoch`` (read BEFORE the build, so a
    request that lands mid-build still fires on the next turn)."""
    agent._prompt_refresh_epoch = epoch
    if epoch:
        _persist_epoch(agent, epoch)


def _persist_epoch(agent: Any, epoch: int) -> bool:
    from agent.agent_init_session import agent_interface

    db = getattr(agent, "_session_db", None)
    if not db:
        return True
    store = agent_interface(agent)
    try:
        (store.sessions.patch_model_config if store is not None
         else db.patch_session_model_config)(agent.session_id, {SESSION_EPOCH_KEY: epoch})
    except Exception:
        logger.warning("Could not record the prompt refresh epoch (session=%s); the refresh re-fires "
                       "next turn.", agent.session_id, exc_info=True)
        return False
    return True


def rebuild_for_refresh(agent: Any, system_message: Any, conversation_history: Any, epoch: int) -> None:
    """Rebuild the session's prompt from current sources and persist it with ``epoch``."""
    from agent.agent_init_session import agent_interface
    from agent.prompt_builder import clear_skills_system_prompt_cache
    from agent.surface_switch import stage_surface_switch_note
    from hermes_cli.observability.shared_metrics_efficiency import record_cache_break

    logger.info("Operator requested a system prompt refresh (epoch %d) for session %s; rebuilding it "
                "from current SOUL.md, skills and context files (one-time prefix-cache break).",
                epoch, agent.session_id)
    # Same boundary compaction uses: memory reloads from disk, plugin sections re-render.
    agent._invalidate_system_prompt()
    agent._auto_load_skills_resolved = False  # pinned skills (skills.auto_load) re-read too
    # As in the Bot Chat capability refresh: build the index from disk, not a cached render.
    clear_skills_system_prompt_cache(clear_snapshot=True)
    agent._cached_system_prompt = agent._build_system_prompt(system_message)
    record_cache_break(agent, "system_prompt_rebuild")
    stage_surface_switch_note(agent, agent._cached_system_prompt, conversation_history)
    db = getattr(agent, "_session_db", None)
    if db:
        store = agent_interface(agent)
        try:
            (store.sessions if store is not None else db).update_system_prompt(agent.session_id,
                                                                               agent._cached_system_prompt)
            persist_plugin_sections_digest(agent)
        except Exception:
            logger.warning("Could not persist the refreshed system prompt (session=%s); the refresh "
                           "re-fires next turn.", agent.session_id, exc_info=True)
            return
    if _persist_epoch(agent, epoch):
        agent._prompt_refresh_epoch = epoch


def refresh_warm_prompt(agent: Any, system_message: Any, conversation_history: Any) -> None:
    """An agent kept warm across turns (gateway agent cache, TUI/Desktop) adopts a refresh request
    recorded after its prompt was set. Agents whose prompt did not come from the restore/build path
    (seeded maintenance agents, forks) carry no epoch and are left alone."""
    seen = getattr(agent, "_prompt_refresh_epoch", None)
    if agent._cached_system_prompt is None or not isinstance(seen, int) or not conversation_history:
        return
    epoch = requested_epoch(agent)
    if epoch > seen:
        rebuild_for_refresh(agent, system_message, conversation_history, epoch)


def adopt_memory_opt_out(agent: Any, system_message: Any = None, conversation_history: Any = None) -> None:
    """A warm agent (gateway agent cache, TUI/Desktop/classic CLI session) whose user turned
    ``memory.memory_enabled`` off since it was built stops carrying MEMORY.md and GOALS.md from this
    turn: memory writes refuse, the memory tool loses its ``goals`` target (or drops, with the user
    profile off too), and a prompt holding either block is rebuilt as a continuation
    (``continue_without_memory``: no ``on_session_start``). While the setting is unchanged nothing
    is touched: same tools, same prompt bytes."""
    store = agent._memory_store
    if store is None or not agent._memory_enabled:
        return
    # health: allow PLC0415 -- runs every turn in restricted children (update) that must not import the tool layer
    from tools.memory_tool import get_builtin_memory_store_flags
    memory_on, user_on = get_builtin_memory_store_flags()
    if memory_on:
        return
    # health: allow PLC0415 -- only on the opt-out transition; see above
    from agent.tool_snapshot import _agent_tools_lock, _def_name, _drop_opted_out_goals_target, persist_agent_tool_names
    # health: allow PLC0415 -- only on the opt-out transition; see above
    from tools.registry import registry
    # health: allow PLC0415 -- only on the opt-out transition; see above
    from tools.schema_sanitizer import sanitize_tool_schemas
    agent._memory_enabled = store.memory_enabled = False
    current = registry.definition_for("memory") if user_on else None  # None: the tool backs no store now
    fresh = {"memory": sanitize_tool_schemas([current])[0]} if current else {}
    tools = _drop_opted_out_goals_target(agent, list(agent.tools or []), fresh)
    if tools != agent.tools:
        with _agent_tools_lock:
            agent.tools, agent.valid_tool_names = tools, {_def_name(t) for t in tools}
        persist_agent_tool_names(agent)
    prompt = agent._cached_system_prompt
    if prompt and opted_out_memory_in_prompt(prompt):
        continue_without_memory(agent, prompt, system_message, conversation_history)


def continue_without_memory(agent: Any, prompt: str, system_message: Any, conversation_history: Any,
                            session_row: Any = None) -> None:
    """Rebuild a CONTINUING session's prompt without the MEMORY.md/GOALS.md blocks the user opted out
    of, like ``rebuild_for_refresh``: history, session id and the tools[] pin are kept,
    ``on_session_start`` does not fire, plugin sections keep the bytes this session froze (parsed
    from *prompt*, not re-rendered), and no other cache is cleared. Persisted, so a resume restores
    the new bytes verbatim."""
    from agent.agent_init_session import agent_interface
    from agent.surface_switch import stage_surface_switch_note
    from agent.system_prompt import restore_plugin_prompt_sections
    from hermes_cli.observability.shared_metrics_efficiency import record_cache_break

    logger.info("Memory turned off for session %s; rebuilding its prompt without MEMORY.md/GOALS.md "
                "(one-time prefix-cache break).", agent.session_id)
    if not hasattr(agent, "_plugin_system_prompt_sections_snapshot"):  # a warm agent keeps its own frozen bytes
        restore_plugin_prompt_sections(agent, prompt, session_row)
    agent._cached_system_prompt = agent._build_system_prompt(system_message)
    record_cache_break(agent, "system_prompt_rebuild")
    stage_surface_switch_note(agent, agent._cached_system_prompt, conversation_history)
    db = getattr(agent, "_session_db", None)
    if not db:
        return
    store = agent_interface(agent)
    try:
        (store.sessions if store is not None else db).update_system_prompt(agent.session_id,
                                                                           agent._cached_system_prompt)
        persist_plugin_sections_digest(agent)
    except Exception:
        logger.warning("Could not persist the memory opt-out prompt (session=%s); it rebuilds again "
                       "next turn.", agent.session_id, exc_info=True)


def opted_out_memory_in_prompt(prompt: str) -> bool:
    """Whether *prompt* carries a MEMORY.md or GOALS.md block (both follow ``memory.memory_enabled``)."""
    # health: allow PLC0415 -- keeps the tool layer out of this module's import (restricted update child)
    from tools.memory_tool_store import MEMORY_BLOCK_HEADERS
    return any(MEMORY_BLOCK_HEADERS[k] in prompt for k in ("memory", "goals"))


def plugin_sections_digest_patch(agent: Any) -> dict:
    """``model_config`` patch to write WITH the agent's current prompt: its digest, or ``None``
    (removes a stale key) when the prompt has no plugin container. Empty when nothing rendered."""
    digest = getattr(agent, "_plugin_sections_digest", None)
    if digest is None or _worker_owned_row(agent):
        return {}
    return {PLUGIN_SECTIONS_DIGEST_KEY: digest or None}


def _worker_owned_row(agent: Any) -> bool:
    """A managed worker may write only its declared sidecar keys, and the digest is not one: its
    sessions carry none, so a resume restores no plugin block from them (the safe default)."""
    from agent.runtime_session_store import RuntimeSessionStore, is_worker_process
    return is_worker_process() or isinstance(getattr(agent, "_session_db", None), RuntimeSessionStore)


def persist_plugin_sections_digest(agent: Any) -> None:
    """Write the digest beside a prompt just saved to an EXISTING row (a missing row is created
    later with the digest in its initial ``model_config``)."""
    patch = plugin_sections_digest_patch(agent)
    db = getattr(agent, "_session_db", None)
    if not patch or not db or not getattr(agent, "session_id", None):
        return
    try:
        from agent.agent_init_session import agent_interface
        store = agent_interface(agent)
        (store.sessions.patch_model_config if store is not None
         else db.patch_session_model_config)(agent.session_id, patch)
    except Exception:
        logger.debug("Could not record the plugin sections digest (session=%s)", agent.session_id, exc_info=True)


def save_prompt_with_plugin_digest(agent: Any, store: Any, prompt: str) -> None:
    """Write *prompt* to the agent's existing session row and, with it, that prompt's plugin digest."""
    (store.sessions if store is not None else agent._session_db).update_system_prompt(agent.session_id, prompt)
    persist_plugin_sections_digest(agent)
