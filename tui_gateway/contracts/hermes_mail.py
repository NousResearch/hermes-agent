"""Contracts for native Hermes Mail status and human control actions."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from .base import JsonValue, Result
from .common import ProfileParams
from .registry import method


class HermesMailStatusParams(ProfileParams):
    """Fetch the current Hermes Mail workspace view for the signed-in user."""


class HermesMailControlParams(ProfileParams):
    """Dispatch a typed Hermes Mail control action on behalf of the signed-in user."""

    action: dict[str, JsonValue] = Field(description="HermesMailAction payload (must include 'kind').")


class HermesMailControlResult(Result):
    """Response from ``hermes_mail.status`` or ``hermes_mail.control``."""

    available: bool
    view: dict[str, Any] | None = None
    links: dict[str, Any] | None = None
    expires_at: str | None = None
    sync_state: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None


method(
    "hermes_mail.status",
    params=HermesMailStatusParams,
    result=HermesMailControlResult,
    doc="Read the signed-in user's Hermes Mail status, inboxes, approvals, held mail, and claimability.",
)

method(
    "hermes_mail.control",
    params=HermesMailControlParams,
    result=HermesMailControlResult,
    doc="Run a human-initiated Hermes Mail action (claim, settings, approve/discard, release/block, compose, calendar, trust codes).",
)
