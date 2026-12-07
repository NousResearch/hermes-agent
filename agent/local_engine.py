"""Local Engine ABC.

A local engine is something that serves models from this machine behind an OpenAI-compatible
endpoint: the built-in llama.cpp runtime, or one a plugin adds through
:meth:`PluginContext.register_local_engine`. Local Models (the dashboard and ``hermes models``
surfaces) and the model picker's Local group list every registered engine's models, and a chat on
one of them starts through that engine.

Model ids: the wire model is the qualified Hermes id (``<engine.name>:<model>``; llama.cpp's are
bare). An engine's own methods take and return its *unqualified* ids; qualifying is the registry's
job (:func:`agent.local_engine_registry.qualify`).

Threading and scope: :meth:`LocalEngine.ensure_ready` is called from the resolver on any thread,
inside the caller's profile scope. It must return within ``budget_s`` seconds or raise
:class:`EngineUnavailable`; its message is shown to the user as is. The framework enforces this:
:mod:`agent.local_engine_call` stops waiting for a call past its deadline. The other methods back UI
calls and must be cheap enough for a request handler. :meth:`~LocalEngine.availability` and
:meth:`~LocalEngine.is_available` run on every picker paint: no network, no long waits.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Literal

from agent.provider_base import ProviderBase

EngineState = Literal["stopped", "not_running", "unloaded", "loading", "loaded", "unknown"]


@dataclass(frozen=True)
class EngineAvailability:
    """Whether the engine can run here; ``reason`` says why not (user-facing)."""

    installed: bool
    version: str | None = None
    update_available: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class EngineModel:
    id: str
    display_name: str
    state: EngineState = "unknown"
    size_bytes: int | None = None
    context_length: int | None = None
    vision: bool | None = None
    detail: str | None = None


@dataclass(frozen=True)
class EngineEndpoint:
    base_url: str
    api_key: str


@dataclass(frozen=True)
class EngineStatus:
    server_running: bool
    stopped: bool = False
    detail: str | None = None


@dataclass(frozen=True)
class EngineField:
    """One input of :meth:`LocalEngine.add_model_form`."""

    key: str
    label: str
    type: Literal["str", "int", "bool", "path", "choice"] = "str"
    default: Any = None
    required: bool = False
    help: str | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineForm:
    title: str
    fields: tuple[EngineField, ...]
    submit_label: str = "Add"


class EngineUnavailable(RuntimeError):
    """The engine cannot serve the request now; the message is user-facing."""


class EngineBusy(RuntimeError):
    """The engine is mid-operation (loading, starting); retry later. The message is user-facing."""


class LocalEngine(ProviderBase):
    """A local model engine. ``name`` and ``display_name`` come from :class:`ProviderBase`;
    ``name`` matches ``[a-z][a-z0-9-]{1,31}`` and ``llamacpp`` is reserved."""

    def is_available(self) -> bool:
        return self.availability().installed

    @abc.abstractmethod
    def availability(self) -> EngineAvailability:
        """Installed/version/update state."""

    @abc.abstractmethod
    def status(self) -> EngineStatus:
        """Whether the engine's server is up."""

    @abc.abstractmethod
    def list_models(self) -> list[EngineModel]:
        """Models this engine can serve, unqualified ids.

        May run inside :func:`agent.local_engine_gpu.make_room` (which holds a module lock): do not
        hold a lock of your own across a ``make_room`` call that this method would also take."""

    @abc.abstractmethod
    def ensure_ready(self, model_id: str, budget_s: float) -> EngineEndpoint:
        """Make ``model_id`` servable (start, load) and return the endpoint to call, within ``budget_s``
        or raise :class:`EngineUnavailable`."""

    @abc.abstractmethod
    def load(self, model_id: str) -> str:
        """Load a model into memory; returns a one-line result for the user."""

    @abc.abstractmethod
    def eject(self, model_id: str) -> str:
        """Unload a model from memory; returns a one-line result for the user.

        Runs inside :func:`agent.local_engine_gpu.make_room` when another engine needs the GPU, with its
        module lock held: do not hold a lock of your own across a ``make_room`` call that this method
        would also take, and do not call ``make_room`` from here (a nested call returns ``[]``)."""

    @abc.abstractmethod
    def start(self) -> str:
        """Start the engine's server; returns a one-line result for the user."""

    @abc.abstractmethod
    def stop(self) -> str:
        """Stop the engine's server; returns a one-line result for the user."""

    def add_model_form(self) -> EngineForm | None:
        """The form for adding a model, or None when the engine has no add flow."""
        return None

    def add_model(self, values: dict[str, Any]) -> EngineModel:
        """Add a model from :meth:`add_model_form`'s submitted values."""
        raise NotImplementedError

    def remove_model(self, model_id: str) -> str:
        """Remove a model; returns a one-line result for the user."""
        raise NotImplementedError

    def capabilities(self, model_id: str) -> dict[str, Any]:
        return {}

    def loaded_vram_mib(self) -> int | None:
        return None

    def current_endpoint(self) -> EngineEndpoint | None:
        """The running server's endpoint with no side effects (the picker's "current" match), else None."""
        return None
