"""Typed answers accepted by hook producers."""

from dataclasses import dataclass
from collections.abc import Mapping
from enum import StrEnum
from typing import TypeAlias

from .projection import (
    InputJson,
)

class FailoverReason(StrEnum):
    """Why a model call failed. Hermes uses it to choose retry, compression, rotation or fallback."""

    auth = "auth"
    auth_permanent = "auth_permanent"
    billing = "billing"
    rate_limit = "rate_limit"
    upstream_rate_limit = "upstream_rate_limit"
    upstream_blocked = "upstream_blocked"
    region_blocked = "region_blocked"
    overloaded = "overloaded"
    server_error = "server_error"
    timeout = "timeout"
    ssl_cert_verification = "ssl_cert_verification"
    context_overflow = "context_overflow"
    payload_too_large = "payload_too_large"
    image_too_large = "image_too_large"
    image_corrupt = "image_corrupt"
    model_not_found = "model_not_found"
    provider_policy_blocked = "provider_policy_blocked"
    data_policy_denied = "data_policy_denied"
    content_policy_blocked = "content_policy_blocked"
    guardrail_blocked = "guardrail_blocked"
    model_entitlement = "model_entitlement"
    incomplete_response = "incomplete_response"
    format_error = "format_error"
    role_alternation = "role_alternation"
    invalid_encrypted_content = "invalid_encrypted_content"
    multimodal_tool_content_unsupported = "multimodal_tool_content_unsupported"
    reasoning_mandatory = "reasoning_mandatory"
    reasoning_configuration = "reasoning_configuration"
    thinking_signature = "thinking_signature"
    long_context_tier = "long_context_tier"
    oauth_long_context_beta_forbidden = "oauth_long_context_beta_forbidden"
    llama_cpp_grammar_pattern = "llama_cpp_grammar_pattern"
    unknown = "unknown"


@dataclass(frozen=True, slots=True)
class ToolBlock:
    """Refuse the tool call. The model receives `message`."""

    message: str


@dataclass(frozen=True, slots=True)
class RequestApproval:
    """Ask the user to approve the tool call. `rule_key` sets what an "always" answer covers."""

    message: str | None = None
    rule_key: str | None = None


@dataclass(frozen=True, slots=True)
class ModifyArgs:
    """Merge `patch` into the tool's arguments."""

    patch: Mapping[str, InputJson]


@dataclass(frozen=True, slots=True)
class ReplaceOutput:
    """Replace the captured terminal output."""

    text: str


@dataclass(frozen=True, slots=True)
class ReplaceResult:
    """Replace the tool result the model receives."""

    text: str


@dataclass(frozen=True, slots=True)
class BlockTurn:
    """End the turn before any model request and show `message` as the reply."""

    message: str


@dataclass(frozen=True, slots=True)
class AddContext:
    """Append `text` to this turn's user message. The system prompt stays unchanged."""

    text: str


@dataclass(frozen=True, slots=True)
class ContinueTurn:
    """Keep the turn going with `message` as its next instruction."""

    message: str


@dataclass(frozen=True, slots=True)
class Classification:
    """Claim a failed model call and override how Hermes recovers. `None` keeps the default for a field."""

    reason: FailoverReason
    retryable: bool | None = None
    should_compress: bool | None = None
    should_rotate_credential: bool | None = None
    should_fallback: bool | None = None
    message: str | None = None
    error_context: Mapping[str, InputJson] | None = None


@dataclass(frozen=True, slots=True)
class Notice:
    """Show `text` to the user when the session closes. It never becomes a model turn."""

    text: str


@dataclass(frozen=True, slots=True)
class Skip:
    """Drop the incoming message without a reply or a turn."""

    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RewriteText:
    """Replace the incoming message's text and continue."""

    text: str


@dataclass(frozen=True, slots=True)
class Allow:
    """Let the incoming message through to the normal authorization checks."""


@dataclass(frozen=True, slots=True)
class BlockText:
    """Suppress the outbound message; deliver `text` instead when non-empty."""

    text: str | None = None


@dataclass(frozen=True, slots=True)
class Handled:
    """Consume the message without an agent turn. `reply` is sent when it is not empty."""

    reply: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptionOverrides:
    """Change the model, language or prompt of one transcription. `None` keeps the current value."""

    model: str | None = None
    language: str | None = None
    prompt: str | None = None


ToolDecision: TypeAlias = ToolBlock | RequestApproval
"""Answers accepted by `tool.before_call`."""
TurnAction: TypeAlias = BlockTurn | AddContext
"""Answers accepted by `turn.before_start`."""
GatewayAction: TypeAlias = Skip | RewriteText | Allow
"""Answers accepted by `gateway.before_dispatch`."""
OutboundTextAction: TypeAlias = BlockText | RewriteText | Allow
"""Answers accepted by `gateway.before_text_send`."""
@dataclass(frozen=True, slots=True)
class SkipSkills:
    """Skip automatic skill review without suppressing memory review."""
