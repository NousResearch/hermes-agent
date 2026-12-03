from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import httpx2

from tools.mcp.auth.store import CredentialStore, OAuthRecord
from tools.mcp.models import OAuthPhase
from tools.mcp.oauth import acquire_refresh_fence, release_refresh_fence

logger = logging.getLogger("tools.mcp.auth.coordinator")


@dataclass(frozen=True, kw_only=True, slots=True)
class RefreshOutcome:
    status: Literal["refreshed", "needs_login", "transient_error"]
    record: OAuthRecord | None = None
    error: str = ""
    error_code: str = ""


async def discover_metadata_parallel(
    client: httpx.AsyncClient,
    urls: Sequence[str],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    if not urls:
        return None

    async def _probe(url: str) -> tuple[str, dict[str, Any]] | None:
        try:
            resp = await client.get(url, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return (url, data)
        except (httpx.HTTPError, httpx2.HTTPError, ValueError, OSError):
            return None
        return None

    results = await asyncio.gather(*(_probe(u) for u in urls), return_exceptions=False)
    for item in results:
        if item is not None:
            return item
    return None


@dataclass
class _ServerAuthState:
    phase: OAuthPhase = OAuthPhase.IDLE
    in_flight: dict[str, asyncio.Future[RefreshOutcome]] = field(default_factory=dict)


class OAuthCoordinator:
    def __init__(self, store: CredentialStore) -> None:
        self._store = store
        self._states: dict[str, _ServerAuthState] = {}

    @property
    def store(self) -> CredentialStore:
        return self._store

    def phase_of(self, server_name: str) -> OAuthPhase:
        state = self._states.get(server_name)
        return state.phase if state is not None else OAuthPhase.IDLE

    async def refresh_once(
        self,
        server_name: str,
        *,
        failed_access_token: str,
        do_refresh: Callable[[OAuthRecord], Awaitable[RefreshOutcome]],
        lock_timeout_s: float = 30.0,
    ) -> RefreshOutcome:
        state = self._states.setdefault(server_name, _ServerAuthState())
        existing = state.in_flight.get(failed_access_token)
        if existing is not None:
            return await asyncio.shield(existing)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[RefreshOutcome] = loop.create_future()
        state.in_flight[failed_access_token] = future
        state.phase = OAuthPhase.REFRESHING

        try:
            outcome = await self._run_fenced_refresh(
                server_name,
                failed_access_token=failed_access_token,
                do_refresh=do_refresh,
                lock_timeout_s=lock_timeout_s,
            )
            if outcome.status == "needs_login":
                state.phase = OAuthPhase.NEEDS_LOGIN
            else:
                state.phase = OAuthPhase.IDLE
            if not future.done():
                future.set_result(outcome)
            return outcome
        except Exception as exc:
            logger.exception("OAuth refresh failed for MCP server '%s'", server_name)
            state.phase = OAuthPhase.IDLE
            err_outcome = RefreshOutcome(status="transient_error", error=str(exc))
            if not future.done():
                future.set_result(err_outcome)
            return err_outcome
        finally:
            if state.in_flight.get(failed_access_token) is future:
                del state.in_flight[failed_access_token]

    async def _run_fenced_refresh(
        self,
        server_name: str,
        *,
        failed_access_token: str,
        do_refresh: Callable[[OAuthRecord], Awaitable[RefreshOutcome]],
        lock_timeout_s: float,
    ) -> RefreshOutcome:
        lock_path = self._store.lock_path(server_name)
        fd = await acquire_refresh_fence(lock_path, timeout=lock_timeout_s)
        try:
            current = self._store.get_oauth(server_name)
            if current is None:
                return RefreshOutcome(status="needs_login", error="no stored token")
            if current.access_token != failed_access_token:
                return RefreshOutcome(status="refreshed", record=current)
            if not current.refresh_token:
                self._store.cas_delete_oauth(server_name, expected_access_token=failed_access_token)
                return RefreshOutcome(status="needs_login", error="no refresh token")

            outcome = await do_refresh(current)
            if outcome.status == "refreshed" and outcome.record is not None:
                self._store.put_oauth(server_name, outcome.record)
                return outcome
            if outcome.status == "needs_login" and outcome.error_code == "invalid_grant":
                self._store.cas_delete_oauth(server_name, expected_access_token=failed_access_token)
            return outcome
        finally:
            release_refresh_fence(fd)

    async def authorize_transactional(
        self,
        server_name: str,
        perform_login: Callable[[], Awaitable[OAuthRecord]],
    ) -> OAuthRecord:
        state = self._states.setdefault(server_name, _ServerAuthState())
        previous = self._store.get_oauth(server_name)
        state.phase = OAuthPhase.AUTHORIZING
        try:
            fresh = await perform_login()
            self._store.put_oauth(server_name, fresh)
            state.phase = OAuthPhase.IDLE
            return fresh
        except Exception:
            if previous is not None:
                self._store.put_oauth(server_name, previous)
            state.phase = OAuthPhase.NEEDS_LOGIN if previous is None else OAuthPhase.IDLE
            raise

    def logout(self, server_name: str) -> None:
        self._store.delete_oauth(server_name)
        self._states.pop(server_name, None)

    def reset_for_loop_shutdown(self) -> None:
        for state in self._states.values():
            for fut in state.in_flight.values():
                if not fut.done():
                    fut.cancel()
        self._states.clear()
