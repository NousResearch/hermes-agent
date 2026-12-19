"""Public Python declarations for Hermes plugins."""

from . import terminal
from .commands import CliArgument, CliContext, CliResult
from .invocation import CommandContext, HookContext, ToolCall
from .snapshots import ModelOutput
from .hooks import (
    approval,
    command,
    curator,
    gateway,
    input,
    kanban,
    model,
    review,
    session,
    skill,
    stream,
    subagent,
    tool,
    transcription,
    turn,
)
from .plugin import Plugin
from .tools import ToolError, ToolParams
from .services import (
    LlmService,
    ModelServices,
    NavigationDecision,
    OAuthError,
    OAuthResponse,
    OAuthService,
    OAuthStatus,
    PolicyService,
    RedactionService,
    SecretsService,
    Services,
    SessionService,
    SettingsService,
    SetupContext,
)

API_VERSION: str = "1.0"
"""Version of the Python plugin API, independent of the Hermes release and plugin manifest version."""

__all__ = [
    "API_VERSION",
    "CliArgument",
    "CliContext",
    "CliResult",
    "CommandContext",
    "HookContext",
    "LlmService",
    "ModelOutput",
    "ModelServices",
    "NavigationDecision",
    "OAuthError",
    "OAuthResponse",
    "OAuthService",
    "OAuthStatus",
    "Plugin",
    "PolicyService",
    "RedactionService",
    "SecretsService",
    "Services",
    "SessionService",
    "SettingsService",
    "SetupContext",
    "ToolCall",
    "ToolError",
    "ToolParams",
    "approval",
    "command",
    "curator",
    "gateway",
    "input",
    "kanban",
    "model",
    "review",
    "session",
    "skill",
    "stream",
    "subagent",
    "terminal",
    "tool",
    "transcription",
    "turn",
]
