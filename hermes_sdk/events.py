"""Values supplied by Hermes, never by the model."""

from dataclasses import dataclass, field
from enum import Enum

from .services import Services, SessionService


@dataclass(frozen=True, slots=True, kw_only=True)
class _Invocation:
    _services: Services | None = field(default=None, repr=False)
    _session: SessionService | None = field(default=None, repr=False)

    @property
    def services(self) -> Services:
        if self._services is None:
            raise RuntimeError("No profile services bound to this invocation")
        return self._services

    @property
    def session(self) -> SessionService:
        if self._session is None:
            raise RuntimeError("No session bound to this invocation")
        return self._session


@dataclass(frozen=True, slots=True)
class ToolCall(_Invocation):
    """The chat that invoked a tool. Outside a chat the session ID is empty."""

    session_id: str


@dataclass(frozen=True, slots=True)
class HookContext(_Invocation):
    """Identity of the plugin receiving the event."""

    plugin_id: str


@dataclass(frozen=True, slots=True)
class CommandContext(_Invocation):
    """The surface and session that submitted a slash command."""

    session_id: str
    session_key: str
    platform: str
    source: str


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """The assistant reply before Hermes stores it for the turn."""

    response_text: str
    session_id: str
    model: str
    platform: str
    turn_id: str | None


class model(Enum):
    """Events produced by the model during a turn."""

    output = "transform_llm_output"
