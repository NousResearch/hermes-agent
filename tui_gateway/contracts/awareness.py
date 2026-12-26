"""Contracts for watching connected accounts: the per-account switch and what it is doing."""

from __future__ import annotations

from pydantic import Field

from .base import Result
from .common import ProfileParams
from .registry import method


class AwarenessAccount(Result):
    # ``<app>@<connection id>`` or ``mcp:<server>``; accepted by ``awareness.watch.set``.
    key: str
    label: str
    # None for an MCP server that has not been read yet.
    app: str | None = None
    connection_id: str | None = None
    mcp_server: str | None = None
    last_ok_at: str | None = None
    # Why the last check failed; None while checks work.
    error: str | None = None
    # The last check failed because a person must sign in to the account again.
    sign_in: bool = False
    # The job that checks accounts is paused or gone; turning the account on again starts it.
    paused: bool


class AwarenessStatusResult(Result):
    accounts: list[AwarenessAccount]
    watchable_apps: list[str]
    alerts_today: int
    waiting_for_digest: int
    next_digest_at: str | None = None
    # Why this profile cannot watch accounts; None when it can.
    watch_refusal: str | None = None


method(
    "awareness.status",
    params=ProfileParams,
    result=AwarenessStatusResult,
    doc="The watched accounts of the scoped profile, their last check, and today's alerts.",
)


class AwarenessWatchSetParams(ProfileParams):
    # ``<app>``, ``<app>/<account name>``, ``<app>@<connection id>`` or ``mcp:<server>``.
    account: str = Field(min_length=1, max_length=200)
    on: bool


class AwarenessWatchSetResult(Result):
    key: str
    label: str
    watching: bool
    changed: bool
    # Saved, but the account needs something from the user before it can be checked.
    warning: str | None = None


method(
    "awareness.watch.set",
    params=AwarenessWatchSetParams,
    result=AwarenessWatchSetResult,
    doc="Turn watching of one account on or off, as ``hermes connectors watch`` does.",
)
