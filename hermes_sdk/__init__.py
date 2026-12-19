"""Public Python declarations for Hermes plugins.

Note: `input` is a hook namespace export (retained for compatibility) that
shadows Python's builtin `input` when imported directly. Prefer
`from hermes_sdk import hooks` (`hooks.input`) or `from hermes_sdk import input as human_input`.
"""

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
    terminal,
    tool,
    transcription,
    turn,
)
from .plugin import Plugin
from .tools import ToolError, ToolParams
from .services import (
    LlmService,
    MediaKind,
    ModelServices,
    NavigationDecision,
    OAuthError,
    OAuthFailure,
    OAuthResponse,
    OAuthService,
    OAuthState,
    OAuthStatus,
    PolicyService,
    RedactionService,
    SecretsService,
    Services,
    SessionService,
    SettingsService,
    SetupContext,
    StateService,
)

__all__ = [
    "CliArgument",
    "CliContext",
    "CliResult",
    "CommandContext",
    "HookContext",
    "LlmService",
    "MediaKind",
    "ModelOutput",
    "ModelServices",
    "NavigationDecision",
    "OAuthError",
    "OAuthFailure",
    "OAuthResponse",
    "OAuthService",
    "OAuthState",
    "OAuthStatus",
    "Plugin",
    "PolicyService",
    "RedactionService",
    "SecretsService",
    "Services",
    "SessionService",
    "SettingsService",
    "SetupContext",
    "StateService",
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
