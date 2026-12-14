"""The built-in runtimes by name, the runtime that owns an agent's turns, and the host's entry points into it."""

from __future__ import annotations

import weakref
from typing import Any, Optional

from agent.runtimes.base import AgentRuntime, Fate, Handoff, PreparedTurn
from agent.runtimes.codex_app_server import CODEX_APP_SERVER
from agent.runtimes.hermes import HERMES

RUNTIMES: dict[str, AgentRuntime] = {runtime.name: runtime for runtime in (HERMES, CODEX_APP_SERVER)}

# The runtime that last claimed each live agent's session (``start_turn``); weak, so a closed agent drops out.
_claimed: weakref.WeakKeyDictionary[Any, AgentRuntime] = weakref.WeakKeyDictionary()


def runtime_named(word: Any) -> Optional[AgentRuntime]:
    """The runtime a user selects by ``word`` (its name or an alias), or None."""
    key = str(word or "").strip().lower()
    return next((rt for rt in RUNTIMES.values() if key == rt.name or key in rt.aliases), None)


def runtime_choices() -> tuple[str, ...]:
    """The words that select a runtime, names first."""
    return tuple(RUNTIMES) + tuple(alias for rt in RUNTIMES.values() for alias in rt.aliases)


def runtime_for_api_mode(api_mode: Any) -> AgentRuntime:
    """The runtime whose api_mode this is; any other api_mode is a provider transport, which Hermes runs."""
    mode = str(api_mode or "").strip().lower()
    return next((rt for rt in RUNTIMES.values() if rt.api_mode and rt.api_mode == mode), HERMES)


def turn_runtime(agent: Any) -> AgentRuntime:
    """The runtime that runs ``agent``'s turns (its api_mode is the route's stamped choice)."""
    return runtime_for_api_mode(getattr(agent, "api_mode", None))


def _claim(agent: Any, runtime: AgentRuntime) -> None:
    """``runtime`` is about to run a turn of ``agent``'s session: every other runtime releases what it holds for the
    session, which would miss this turn. Once per agent and runtime change (an agent built or switched onto a
    runtime), so later turns on the same runtime pay nothing."""
    if _claimed.get(agent) is runtime:
        return
    for other in RUNTIMES.values():
        if other is not runtime:
            other.release_binding(agent)
    _claimed[agent] = runtime


def start_turn(agent: Any, turn: PreparedTurn,
               runtime: Optional[AgentRuntime] = None) -> dict[str, Any] | Handoff:
    """The one entry point for a host-prepared turn: ``runtime`` (default: the agent's) claims the session and runs
    it."""
    runtime = runtime or turn_runtime(agent)
    _claim(agent, runtime)
    return runtime.run_turn(agent, turn)


def send(agent: Any, text: str, *, redirect: bool = False, ticket: Any = None, voice: Optional[str] = None) -> Fate:
    """The one entry point for text sent into ``agent``'s running turn, whichever runtime runs it (see
    ``AgentRuntime.send``)."""
    return turn_runtime(agent).send(agent, text, redirect=redirect, ticket=ticket, voice=voice)


def interrupt(agent: Any) -> None:
    """Stop the work in flight of the runtime that runs ``agent``'s turns."""
    turn_runtime(agent).interrupt(agent)


def interrupt_all(agent: Any) -> None:
    """Stop the work in flight of every runtime, for a worker the host abandoned: the turn it is stuck in may belong
    to a runtime the route has since left (a fallback moved it off Codex mid-turn). A runtime with nothing live for
    ``agent`` does nothing."""
    for runtime in RUNTIMES.values():
        runtime.interrupt(agent)
