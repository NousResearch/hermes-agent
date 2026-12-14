"""Whole-turn agent runtimes, dispatched as peers through one contract.

- ``base``: the ``AgentRuntime`` contract (``run_turn`` over a ``PreparedTurn``, ``send`` into a running turn,
  ``interrupt``, ``release_binding``) and its value types.
- ``hermes``: ordinary Hermes, the model/tool loop of ``agent/conversation_loop.py``.
- ``codex_app_server``: the opt-in ``codex app-server`` subprocess (``agent/codex_runtime.py``).
- ``table``: the built-ins by name, the runtime that owns an agent's turns, and the host's entry points
  (``start_turn``, ``send``, ``interrupt``, ``interrupt_all``).
"""

from agent.runtimes.base import AgentRuntime, Fate, Handoff, PreparedTurn
from agent.runtimes.codex_app_server import CODEX_APP_SERVER
from agent.runtimes.hermes import HERMES
from agent.runtimes.table import (
    RUNTIMES, interrupt, interrupt_all, runtime_choices, runtime_for_api_mode, runtime_named, send, start_turn,
    turn_runtime,
)

__all__ = [
    "CODEX_APP_SERVER", "HERMES", "RUNTIMES", "AgentRuntime", "Fate", "Handoff", "PreparedTurn",
    "interrupt", "interrupt_all", "runtime_choices", "runtime_for_api_mode", "runtime_named", "send", "start_turn",
    "turn_runtime",
]
