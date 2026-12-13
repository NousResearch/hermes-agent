"""The opt-in Codex app-server: a ``codex app-server`` subprocess owns the model/tool loop and its thread. The
implementation is ``agent/codex_runtime.py`` (and ``agent/transports/codex_app_server_session.py``); this adapter
uses only its public entry points."""

from __future__ import annotations

from typing import Any, Optional

from agent import codex_runtime
from agent.runtimes.base import AgentRuntime, Fate, Handoff, PreparedTurn

# Codex's own provider; any other provider reaches codex only through its own ``[model_providers.<id>]`` table.
_CODEX_PROVIDERS = frozenset({"openai", "openai-codex"})


class CodexAppServerRuntime(AgentRuntime):
    name = api_mode = "codex_app_server"
    aliases = ("codex",)
    routes = ("it runs openai, openai-codex and named custom providers (codex's own login and config.toml, "
              "never a Hermes credential)")

    def eligible(self, provider: str, requested_provider: str = "") -> bool:
        """``openai`` / ``openai-codex``, and a configured named custom provider (``providers.<name>``) whose id codex
        looks up in its own ``[model_providers.<name>]`` table (#75186). Anonymous ``custom`` has no stable id."""
        if provider in _CODEX_PROVIDERS or requested_provider in _CODEX_PROVIDERS:
            return True
        if provider != "custom" and not provider.startswith("custom:"):
            return False
        from hermes_cli.runtime_provider_custom import codex_model_provider_id
        return bool(codex_model_provider_id(requested_provider or provider))

    def run_turn(self, agent: Any, turn: PreparedTurn) -> dict[str, Any] | Handoff:
        return codex_runtime.run_prepared_turn(agent, turn)

    def send(self, agent: Any, text: str, *, redirect: bool = False, ticket: Any = None,
             voice: Optional[str] = None) -> Fate:
        """A steer or redirect goes into the running codex turn (``turn/steer``): codex has one carrier for the
        user's guidance. With no running turn, or one the user already stopped, nothing takes it."""
        return Fate.DELIVERED if codex_runtime.steer_turn(agent, text) else Fate.MISSED

    def interrupt(self, agent: Any) -> None:
        codex_runtime.interrupt_turn(agent)

    def release_binding(self, agent: Any) -> None:
        codex_runtime.release_thread(agent)


CODEX_APP_SERVER = CodexAppServerRuntime()
