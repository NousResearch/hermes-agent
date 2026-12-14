"""The ``AgentRuntime`` contract: what runs a whole turn for an agent, and how the host reaches the turn while it runs.

A runtime is chosen independently of the provider and model; ``agent.api_mode`` carries the choice the resolver
stamped. Distinct from ``agent.transports.ProviderTransport``, the wire format of one api_mode inside the Hermes loop:
a runtime either IS that loop (Hermes) or owns the model/tool loop in its own native session (Codex app-server).
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class PreparedTurn:
    """One host-prepared turn, as every runtime receives it. ``messages`` is the turn's transcript (the user row
    last), which a runtime extends in place. ``host_state`` and ``prelude`` are the host's own loop state and scripted
    tool calls, which only the Hermes runtime (the host's loop) reads."""
    user_message: Any
    original_user_message: Any
    messages: list
    effective_task_id: str
    turn_id: Any
    should_review_memory: bool = False
    spoken_reply_note: str = ""  # a brief-reply instruction for a spoken turn, the only per-turn note that rides
    host_state: Any = None
    prelude: Any = None


@dataclass(frozen=True)
class Handoff:
    """The runtime's failure activated a configured fallback route: the same user turn continues on Hermes, counting
    the ``api_calls`` this runtime already made."""
    api_calls: int = 0


class Fate(str, enum.Enum):
    """Where ``send`` left the text, never what the model made of it."""
    DELIVERED = "delivered"  # the runtime's own session took it into the running turn
    QUEUED = "queued"        # held for a boundary of the running turn
    MISSED = "missed"        # nothing took it (no running turn, or no safe carrier): the caller still owns the text


class AgentRuntime(ABC):
    """One way to run a turn. ``name`` identifies it to users; ``api_mode`` is what the resolver stamps on a route that
    runs on it (empty for Hermes, whose api_mode is the provider transport's)."""

    name: str
    api_mode: str
    aliases: tuple[str, ...] = ()  # other words that select it (``/model --runtime <word>``)
    routes: str = ""  # which provider routes it can run, for a refused selection

    @abstractmethod
    def eligible(self, provider: str, requested_provider: str = "") -> bool:
        """Whether the resolved provider route can run on this runtime (never changes the route)."""

    @abstractmethod
    def run_turn(self, agent: Any, turn: PreparedTurn) -> dict[str, Any] | Handoff:
        """Run one host-prepared turn and return its result, or a ``Handoff`` when its failure activated a configured
        fallback route that continues the same user turn."""

    @abstractmethod
    def send(self, agent: Any, text: str, *, redirect: bool = False, ticket: Any = None,
             voice: Optional[str] = None) -> Fate:
        """Take ``text`` into the turn running for ``agent``. By default it is the user's guidance, read at the turn's
        next step without stopping it (a steer). ``redirect``: the user's replacement input, which may cut the work
        in flight short. ``ticket`` names a steer the caller may withdraw; ``voice`` says the user spoke it
        (``voice_turn_route.VOICE_ASIDE_MODES``). Stopping the turn is ``interrupt``, not a send."""

    def interrupt(self, agent: Any) -> None:
        """Stop this runtime's own work in flight (the host has already raised its interrupt flags)."""

    def release_binding(self, agent: Any) -> None:
        """Another runtime is about to run a turn of this session, which anything this runtime kept would miss:
        release it, so a return here starts from the transcript."""
