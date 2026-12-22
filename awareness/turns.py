"""Whose turn it is: the user's own conversations, as awareness counts them (the come-back note,
the wake choices and the reactions it learns from).
"""

from __future__ import annotations

from typing import Any

from agent.session_source import session_source_for
from awareness.session import AWARENESS_SESSION_ID, carries_awareness_data, chat_store, in_awareness_lineage
from gateway.config import Platform
from persistence.authority.vocabulary import NOT_CLIENT_LABELS

__all__ = ["in_awareness_session", "own_turn"]

# The owner's own local surfaces (agent.session_source): CLI, TUI (and the Web app, which embeds it),
# Desktop. A finite ``hermes chat -q`` run is a script as often as a person: excluded.
_OWN_SURFACES = frozenset({"cli", "tui", "desktop", "gui"})


def _messaging_labels() -> frozenset[str]:
    """Every messaging platform Hermes ships (as gateway.session_persistence counts them), minus the
    labels that never name a person's chat app (api_server, webhook, a2a, kanban...)."""
    bundled, aliases = Platform._scan_bundled_plugin_platforms()
    return frozenset({platform.value for platform in Platform} | set(bundled) | set(aliases)) - NOT_CLIENT_LABELS


def in_awareness_session(agent: Any) -> bool:
    """Whether the turn runs in a chat Hermes's awareness speaks in (main Hermes's chat once a wake or
    digest landed there, or the working thread): ``awareness.session.carries_awareness_data`` on the
    agent's own store. A managed worker reads it through its own bound store (``chat_store``), never
    the canonical database; any other agent with no interface handle reads as an ordinary turn."""
    from agent.agent_init_session import agent_interface

    session_id = str(getattr(agent, "session_id", "") or "")
    if session_id == AWARENESS_SESSION_ID:
        return True
    return carries_awareness_data(chat_store(agent_interface(agent), getattr(agent, "_session_db", None)), session_id)


def in_working_thread(agent: Any) -> bool:
    """Whether the turn runs in the hidden awareness working thread itself (its lineage's root is
    ``awareness``), never main Hermes's chat: the user's turns there are where they come back."""
    from agent.agent_init_session import agent_interface

    session_id = str(getattr(agent, "session_id", "") or "")
    return session_id == AWARENESS_SESSION_ID or in_awareness_lineage(agent_interface(agent), session_id)


def own_turn(agent: Any) -> bool:
    """An ALLOWLIST of the user's own conversations, judged by the turn's session source (what the
    session is, not only which transport carries it): the CLI, the TUI and Web app, the Desktop app,
    and a direct message on a messaging platform. Everything else is someone or something other than
    the user: an A2A peer, a Kanban worker, the API server, cron (a wake), a subagent, a group chat
    (the whole group would read what the turn adds), the Bot Chat's self-introduction
    (``gateway.session_intro``: the server sends it when it mints the chat)."""
    if getattr(agent, "_delegate_depth", 0) or getattr(agent, "_turn_origin", None):
        return False
    from gateway.session_intro import bot_chat_intro_turn

    if bot_chat_intro_turn():
        return False  # the Bot Chat's self-introduction: the server sent it, not the user
    platform = getattr(agent, "platform", None)
    if not platform:
        return False  # a library caller: no person on the other end
    source = session_source_for(platform)
    if source in _OWN_SURFACES:
        return True
    return source in _messaging_labels() and (getattr(agent, "_chat_type", None) or "dm") == "dm"
