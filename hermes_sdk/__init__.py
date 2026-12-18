"""Public Python declarations for Hermes plugins."""

from .events import CommandContext, HookContext, ModelOutput, ToolCall, model
from .plugin import Plugin, ToolParams
from .services import (
    LlmService,
    RedactionService,
    SecretsService,
    Services,
    SessionService,
    SettingsService,
    SetupContext,
)

__all__ = [
    "CommandContext",
    "HookContext",
    "LlmService",
    "ModelOutput",
    "Plugin",
    "RedactionService",
    "SecretsService",
    "Services",
    "SessionService",
    "SettingsService",
    "SetupContext",
    "ToolCall",
    "ToolParams",
    "model",
]
