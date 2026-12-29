"""Display-only approval requests, prompt sections and session subprocess settings."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias

from .services import Services

__all__ = [
    "ApprovalChoice",
    "ApprovalDecision",
    "ApprovalRequest",
    "ApprovalTransport",
    "Presenter",
    "PromptContent",
    "PromptSession",
    "RedactionPatterns",
    "Resolver",
    "SessionEnv",
    "Surface",
    "SystemPromptSection",
]

ApprovalChoice: TypeAlias = Literal["once", "session", "always", "deny"]
"""The host may offer fewer choices on an individual request."""


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """One answer bound to the request the human saw. Use `request.respond` to construct it."""

    request_id: str
    request_digest: str
    choice: ApprovalChoice


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """Redacted display text and the scopes Hermes permits for this request."""

    schema_version: int
    request_id: str
    digest: str
    command: str
    description: str
    pattern_key: str
    pattern_keys: tuple[str, ...]
    surface: str
    timeout_seconds: float
    allowed_choices: tuple[ApprovalChoice, ...]
    explanation: str = ""
    """What the command does in plain words, or empty (`approvals.explain`)."""

    def respond(self, choice: ApprovalChoice) -> ApprovalDecision:
        """Return the human's choice. Hermes checks scope, deadline and correlation."""
        return ApprovalDecision(self.request_id, self.digest, choice)


@dataclass(frozen=True, slots=True)
class PromptSession:
    """Session facts at prompt creation. An unavailable fact is the empty string."""

    session_id: str = ""
    conversation_id: str = ""
    model: str = ""
    provider: str = ""
    platform: str = ""
    profile_name: str = ""
    cwd: str = ""
    client: str = ""
    client_version: str = ""


Presenter: TypeAlias = Callable[
    [ApprovalRequest], ApprovalDecision | Awaitable[ApprovalDecision]
]
"""Show a human the redacted request and return the answer, optionally asynchronously."""

PromptContent: TypeAlias = str | Callable[[PromptSession], str] | Callable[[PromptSession, Services], str]
"""Static text or a synchronous renderer of session-specific text, optionally taking `services` too."""

Resolver: TypeAlias = Callable[[str], Mapping[str, str | None] | None]
"""A synchronous lookup for one session ID. Return None to contribute no variables."""


@dataclass(frozen=True, slots=True)
class ApprovalTransport:
    """An opt-in human approval presenter, selected by name in security.approval.transport."""

    name: str
    present: Presenter


@dataclass(frozen=True, slots=True)
class SystemPromptSection:
    """Bounded text rendered once for a new session, after memory."""

    id: str
    content: PromptContent
    max_chars: int | None


@dataclass(frozen=True, slots=True)
class RedactionPatterns:
    """Additional token expressions. Built-in redaction stays in effect."""

    patterns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionEnv:
    """Resolve declared subprocess variables by session ID. A null value unsets a variable."""

    names: tuple[str, ...]
    resolver: Resolver


Surface: TypeAlias = (
    ApprovalTransport | SystemPromptSection | RedactionPatterns | SessionEnv
)
"""A local declaration copied in order by Plugin.include."""