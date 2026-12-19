"""Typed answers accepted by hook producers."""

from dataclasses import dataclass
from collections.abc import Mapping
from enum import StrEnum
from typing import TypeAlias

from .projection import (
    InputJson,
)

class FailoverReason(StrEnum):
    """Canonical recovery classification returned by ``model.classify_error``."""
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
    """Block a proposed tool call with a required nonempty message."""

    message: str


@dataclass(frozen=True, slots=True)
class RequestApproval:
    """Require interactive user approval before executing a tool call."""

    message: str | None = None
    rule_key: str | None = None


@dataclass(frozen=True, slots=True)
class ModifyArgs:
    """Shallow-merge a nonempty mapping of replacements into a proposed tool call's arguments."""

    patch: Mapping[str, InputJson]


@dataclass(frozen=True, slots=True)
class ReplaceOutput:
    """Replace captured terminal command output before length truncation."""

    text: str


@dataclass(frozen=True, slots=True)
class ReplaceResult:
    """Replace a tool result before it enters model context."""

    text: str


@dataclass(frozen=True, slots=True)
class BlockTurn:
    """Veto a turn in ``turn.before_start`` with an explanation message."""

    message: str


@dataclass(frozen=True, slots=True)
class AddContext:
    """Append context text alongside the user message for the current turn."""

    text: str


@dataclass(frozen=True, slots=True)
class ContinueTurn:
    """Keep a turn running in ``turn.before_verify`` with a continuation message."""

    message: str


@dataclass(frozen=True, slots=True)
class Classification:
    """Recovery classification and optional retry/fallback hints for a failed model API call."""

    reason: FailoverReason
    retryable: bool | None = None
    should_compress: bool | None = None
    should_rotate_credential: bool | None = None
    should_fallback: bool | None = None
    message: str | None = None
    error_context: Mapping[str, InputJson] | None = None


@dataclass(frozen=True, slots=True)
class Notice:
    """Display a non-vetoing notice when a session reaches finalization."""

    text: str


@dataclass(frozen=True, slots=True)
class Skip:
    """Skip dispatching an inbound gateway message, with an optional reason."""

    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RewriteText:
    """Replace the text of an inbound gateway message before dispatch."""

    text: str


@dataclass(frozen=True, slots=True)
class Allow:
    """Explicitly allow an inbound gateway message and stop further gateway selection."""


@dataclass(frozen=True, slots=True)
class Handled:
    """Consume an admitted gateway message, optionally sending a reply."""

    reply: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptionOverrides:
    """Override model, language, or prompt for a selected speech transcription provider."""
    model: str | None = None
    language: str | None = None
    prompt: str | None = None


ToolDecision: TypeAlias = ToolBlock | RequestApproval
TurnAction: TypeAlias = BlockTurn | AddContext
GatewayAction: TypeAlias = Skip | RewriteText | Allow
@dataclass(frozen=True, slots=True)
class SkipSkills:
    """Skip automatic skill review without suppressing memory review."""
