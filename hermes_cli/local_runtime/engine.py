"""The built-in llama.cpp :class:`~agent.local_engine.LocalEngine` (adapter over this package)."""

from __future__ import annotations

from agent.local_engine import (
    EngineAvailability, EngineEndpoint, EngineModel, EngineStatus, LocalEngine,
)


class LlamaCppEngine(LocalEngine):
    @property
    def name(self) -> str:
        return "llamacpp"

    @property
    def display_name(self) -> str:
        return "llama.cpp"

    def availability(self) -> EngineAvailability:
        return EngineAvailability(installed=False, reason="not wired yet")

    def status(self) -> EngineStatus:
        raise NotImplementedError

    def list_models(self) -> list[EngineModel]:
        raise NotImplementedError

    def ensure_ready(self, model_id: str, budget_s: float) -> EngineEndpoint:
        raise NotImplementedError

    def load(self, model_id: str) -> str:
        raise NotImplementedError

    def eject(self, model_id: str) -> str:
        raise NotImplementedError

    def start(self) -> str:
        raise NotImplementedError

    def stop(self) -> str:
        raise NotImplementedError
