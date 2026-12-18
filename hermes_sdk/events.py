"""Values supplied by Hermes, never by the model."""

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True, slots=True)
class ToolCall:
    """The chat that invoked a tool. Outside a chat the session ID is empty."""

    session_id: str


@dataclass(frozen=True, slots=True)
class HookContext:
    """Identity of the plugin receiving the event."""

    plugin_id: str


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
