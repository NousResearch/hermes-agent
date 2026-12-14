"""Dependency-free plugin declarations and invocation-scoped services."""

from __future__ import annotations

from .plugin import Plugin, current
from .services import (
    EventService,
    LlmService,
    MessagingService,
    RedactionService,
    RpcService,
    Services,
    SessionService,
    SettingsService,
    StateService,
)
from .types import (
    CapabilityGrant,
    ContractViolationError,
    HostRefusedError,
    Json,
    Placement,
    PluginMetadata,
    ProfileInfo,
    ProtocolError,
    RegistrationHandle,
    SdkError,
    ServiceUnavailableError,
    SessionInfo,
    Stability,
    StaleGenerationError,
    ToolError,
    ToolResult,
)

__version__ = "0.1.0"
__all__ = [
    "CapabilityGrant",
    "ContractViolationError",
    "EventService",
    "HostRefusedError",
    "Json",
    "LlmService",
    "MessagingService",
    "Placement",
    "Plugin",
    "PluginMetadata",
    "ProfileInfo",
    "ProtocolError",
    "RedactionService",
    "RegistrationHandle",
    "RpcService",
    "SdkError",
    "ServiceUnavailableError",
    "Services",
    "SessionInfo",
    "SessionService",
    "SettingsService",
    "Stability",
    "StaleGenerationError",
    "StateService",
    "ToolError",
    "ToolResult",
    "current",
]
