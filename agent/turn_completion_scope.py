"""The claimed admission a running turn belongs to, and the one place its completion is recorded
(#164405, #166028).

The gateway sets the claimed execution around the run (``gateway/session_ingress.py``); the context
reaches the agent's thread the same way the turn's latency trace does. A turn's completion is
recorded exactly once its final answer is ACCEPTED, meaning every stop/continuation gate returned
finish, by whichever owner persists that answer: the agent's turn finalizer
(``agent/turn_finalizer.py``, before end-of-turn micro-compaction) or, for an agent without a
writable handle, the gateway's transcript writer (``gateway/run_turn_persistence.py``). A generic
flush never records it: an interim answer a stop gate sends back for more work is not a completion.
Only the turn's own top-level agent records it; a subagent or side agent never completes its
parent's turn.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from persistence.conversation.turn_completion import TurnCompletion, is_final_reply

_CLAIMED: ContextVar[TurnCompletion | None] = ContextVar("claimed_turn_completion", default=None)


@contextmanager
def claimed_turn(admission_id: str, generation: int) -> Iterator[None]:
    token = _CLAIMED.set(TurnCompletion(str(admission_id), int(generation))
                         if type(generation) is int else None)
    try:
        yield
    finally:
        _CLAIMED.reset(token)


def completion_for(agent: Any) -> TurnCompletion | None:
    if getattr(agent, "_delegate_depth", 0) or getattr(agent, "_turn_origin", None):
        return None
    return _CLAIMED.get()


def record_turn_completion(store: Any, session_id: str, message_uid: str | None,
                           completion: TurnCompletion | None = None) -> bool:
    """THE recorder: the accepted final reply ``message_uid`` completes the claimed turn. The store
    writes the record only when that reply is durable, so a record always implies one."""
    completion = _CLAIMED.get() if completion is None else completion
    if completion is None or not message_uid or store is None:
        return False
    return bool(store.messages.record_turn_completion(session_id, completion, message_uid))


def record_accepted_final(agent: Any, messages: list, conversation_history: Any) -> bool:
    """The agent's turn finalizer, once the turn's final answer is accepted: the transcript tail is that
    answer. Flush it first if it is not durable yet (end-of-turn micro-compaction must not be its
    first writer), then record. An agent without a writable handle records nothing here: the
    gateway's transcript writer persists and records that turn."""
    from agent.agent_init_session import agent_interface
    from session_rules.turns import _DB_PERSISTED_MARKER, message_uid_or_none
    completion = completion_for(agent)
    store = agent_interface(agent) if completion is not None else None
    tail = messages[-1] if messages else None
    if store is None or not isinstance(tail, dict) or not is_final_reply(tail):
        return False
    if not tail.get(_DB_PERSISTED_MARKER) or message_uid_or_none(tail) is None:
        agent._flush_messages_to_session_db(messages, conversation_history)
    return record_turn_completion(store, agent.session_id, message_uid_or_none(tail), completion)
