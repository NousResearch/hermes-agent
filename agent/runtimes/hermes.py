"""Ordinary Hermes: the model/tool loop of ``agent/conversation_loop.py`` over the provider transport."""

from __future__ import annotations

from typing import Any, Optional

from agent.runtimes.base import AgentRuntime, Fate, PreparedTurn


class HermesRuntime(AgentRuntime):
    name, api_mode = "hermes", ""

    def eligible(self, provider: str, requested_provider: str = "") -> bool:
        return True

    def run_turn(self, agent: Any, turn: PreparedTurn) -> dict[str, Any]:
        # Imported here: conversation_loop dispatches through this package, so a module-level import is a cycle.
        from agent.conversation_loop import run_hermes_turn
        return run_hermes_turn(agent, turn)

    def send(self, agent: Any, text: str, *, redirect: bool = False, ticket: Any = None,
             voice: Optional[str] = None) -> Fate:
        """A steer waits for the loop's next step; a redirect cancels only the model request in flight (during tool
        execution it waits like a steer)."""
        # Imported here: interrupt_control sends through this package, so a module-level import is a cycle.
        from agent.interrupt_control import queue_steer, redirect_model_request
        if redirect:
            return Fate.QUEUED if redirect_model_request(agent, text, voice=voice) else Fate.MISSED
        return Fate.QUEUED if queue_steer(agent, text, ticket=ticket, voice=voice) else Fate.MISSED


HERMES = HermesRuntime()
