"""Public Python declarations for Hermes plugins."""

from .events import HookContext, ModelOutput, ToolCall, model
from .plugin import Plugin, ToolParams

__all__ = ["HookContext", "ModelOutput", "Plugin", "ToolCall", "ToolParams", "model"]
