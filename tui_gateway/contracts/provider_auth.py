"""Wire contracts for ``provider.auth.*`` (live OAuth provider health & one-click refresh)."""

from __future__ import annotations

from typing import Literal

from .base import Params, Payload, Result
from .registry import method


class ProviderAuthChangedPayload(Payload):
    """``tui_gateway/methods_provider_auth.py``: live OAuth provider auth-health snapshot/transition."""

    provider: str
    provider_label: str
    status: Literal["healthy", "refreshing", "stale", "absent"]
    flow: str
    cli_command: str
    checked_at: float
    reason: str | None = None
    detail: str | None = None
    profile: str | None = None


class ProviderAuthStatusParams(Params):
    profile: str | None = None


class ProviderAuthStatusResult(Result):
    providers: list[ProviderAuthChangedPayload]


class ProviderAuthRefreshParams(Params):
    provider: str
    profile: str | None = None


class ProviderAuthRefreshResult(Result):
    health: ProviderAuthChangedPayload


method("provider.auth.status", params=ProviderAuthStatusParams, result=ProviderAuthStatusResult,
       doc="Current OAuth auth-health snapshots for watched providers in the active profile.")
method("provider.auth.refresh", params=ProviderAuthRefreshParams, result=ProviderAuthRefreshResult,
       doc="Re-read, verify, and hot-swap OAuth credentials for a provider, broadcasting the updated health.")
