"""Who a delegated child or detached fork is, bound once while ``AIAgent`` is constructed.

The builder (``spawn._build_child_agent``, ``background_review.build_cache_parity_fork``, the curator and the
auto-resume stand-in) resolves every identity fact from its parent first, then hands one frozen
``ChildIdentity`` to ``AIAgent(child_identity=...)``. ``init_agent`` binds it right after the session state
defaults and before memory, the context engine (``bind_host``) and ``on_session_start``, so ``host.owner()`` and
every hook describe the same agent from construction onwards; nothing writes these fields after the build.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent.subagents.sessions import SUBAGENT_ID_KEY


@dataclass(frozen=True, slots=True)
class ChildIdentity:
    """A child's identity facts. ``None`` leaves the agent's own default in place (a top-level value)."""

    depth: int = 0  # delegation depth: 0 top level, 1 first-level child
    role: str | None = None  # delegated role after degradation ("leaf" / "orchestrator")
    subagent_id: str | None = None
    parent_subagent_id: str | None = None
    conversation_id: str | None = None  # the delegation tree's conversation, as plugins key it
    sender_id: str | None = None  # who asked, for hooks only ("" nobody)
    cache_scope: str | None = None  # the parent's already-resolved prompt-cache scope
    cache_fork_tag: str | None = None  # slot-keyed cache suffix for a fork whose stream diverges
    write_origin: str | None = None  # memory/skill write provenance ("background_review", ...)
    write_context: str | None = None
    turn_origin: str | None = None  # turn-log tag for a fork sharing its parent's session id
    parent_ref: Callable[[], Any] | None = None  # weakref to the delegating agent
    parent_epoch: Any = None  # the parent's session-reset epoch the child's spend belongs to
    parent_tool_call_id: str | None = None  # the delegate_task call that started this run, for hooks
    delegated_from: str | None = None  # parent session the child's row is marked as delegated from


# Attribute each field is read from by the agent's consumers.
_FIELDS: tuple[tuple[str, str], ...] = (
    ("role", "_delegate_role"),
    ("subagent_id", "_subagent_id"),
    ("parent_subagent_id", "_parent_subagent_id"),
    ("conversation_id", "_inherited_conversation_id"),
    ("sender_id", "_inherited_sender_id"),
    ("cache_scope", "_inherited_cache_scope"),
    ("cache_fork_tag", "_prompt_cache_fork_tag"),
    ("write_origin", "_memory_write_origin"),
    ("write_context", "_memory_write_context"),
    ("turn_origin", "_turn_origin"),
    ("parent_ref", "_delegate_parent_ref"),
    ("parent_epoch", "_delegate_parent_epoch"),
    ("parent_tool_call_id", "_delegate_parent_tool_call_id"),
)


def bind_child_identity(agent: Any, identity: "ChildIdentity | None") -> None:
    """Bind ``identity`` onto ``agent`` during construction (``init_agent``); ``None`` is a top-level agent."""
    if identity is None:
        return
    agent._delegate_depth = identity.depth
    for field, attr in _FIELDS:
        value = getattr(identity, field)
        if value is not None:
            setattr(agent, attr, value)
    if identity.delegated_from:
        # Sidebar marker: subagent sessions stay out of session pickers even when a parent delete orphans them
        # (mirrors /branch's ``_branched_from``); the subagent id finds the stored transcript later (``sessions``).
        agent._session_init_model_config["_delegate_from"] = identity.delegated_from
        if identity.subagent_id:
            agent._session_init_model_config[SUBAGENT_ID_KEY] = identity.subagent_id


__all__ = ["ChildIdentity", "bind_child_identity"]
