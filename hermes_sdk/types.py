"""Values shared by authors and hosts; no discovery, registries, or live handles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeAlias, TypeVar

Json: TypeAlias = str | int | float | bool | None | list["Json"] | dict[str, "Json"]
T_co = TypeVar("T_co", covariant=True)


class Placement(StrEnum):
    PORTABLE = "portable"
    NATIVE_ONLY = "native_only"
    DEVICE_LOCAL = "device_local"


class Stability(StrEnum):
    STABLE = "stable"
    PREVIEW = "preview"
    LEGACY = "legacy"


@dataclass(frozen=True, slots=True)
class PluginMetadata:
    name: str
    version: str = "0.0.0"
    description: str = ""


@dataclass(frozen=True, slots=True)
class SessionInfo:
    session_id: str = ""
    surface: str = ""
    source: str = ""
    cwd: str = ""


@dataclass(frozen=True, slots=True)
class ProfileInfo:
    name: str


@dataclass(frozen=True, slots=True)
class ToolResult(Generic[T_co]):
    """Explicit success. Like a bare return, strings pass through, other values encode as JSON."""

    value: T_co


@dataclass(frozen=True, slots=True)
class ToolError:
    """A user-facing tool failure, distinct from a raised plugin exception."""

    message: str
    code: str | None = None
    retryable: bool = False


@dataclass(frozen=True, slots=True)
class RegistrationHandle:
    """An identifier for a registration, not the host's mutable teardown object."""

    kind: str
    name: str
    generation: int = 0


@dataclass(frozen=True, slots=True)
class CapabilityGrant:
    name: str
    granted: bool = True
    reason: str = ""


class SdkError(RuntimeError):
    """Base for SDK errors. Exceptions raised by author code retain their original type."""


class StaleGenerationError(SdkError):
    """A callback or service outlived the invocation or plugin load that owned it."""


class ContractViolationError(SdkError, TypeError):
    """An argument or result does not implement its declared contract."""


class HostRefusedError(SdkError, ValueError):
    """The host explicitly declined a registration or operation."""


class ProtocolError(SdkError, ValueError):
    """A peer sent a malformed or unexpected frame."""


class ServiceUnavailableError(SdkError):
    """This host or placement does not offer the requested service."""
