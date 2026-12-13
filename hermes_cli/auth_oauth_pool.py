"""Profile-owned OAuth credential lifecycle for model-provider plugins."""

from __future__ import annotations

import stat
import time
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from hermes_cli.auth_constants import AuthError

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

REFRESH_FENCE = "refresh_fence"


class UnspentRefreshToken(Exception):
    """The issuer guarantees the refresh token was not spent, and supplies a delay in seconds."""

    def __init__(self, retry_after: float):
        super().__init__("OAuth refresh temporarily unavailable")
        self.retry_after = retry_after


def browser_login_available() -> bool:
    """Whether the current CLI session can open a local graphical browser."""
    from hermes_cli.auth_device_flow import _can_open_graphical_browser, _is_remote_session

    return not _is_remote_session() and _can_open_graphical_browser()


def owns_oauth_store() -> bool:
    from hermes_cli.auth import _auth_file_path, _global_auth_file_path

    try:
        info = _auth_file_path().lstat()
    except FileNotFoundError:
        return True
    return stat.S_ISREG(info.st_mode) and (info.st_nlink == 1 or _global_auth_file_path() is None)


def refresh_fence_state(entry: PooledCredential) -> tuple[str, int, float]:
    fence = entry.extra.get(REFRESH_FENCE)
    if not isinstance(fence, dict):
        return ("reconnect_required" if REFRESH_FENCE in entry.extra else "ready"), 0, 0
    generation = fence.get("generation")
    if type(generation) is not int or generation < 0:
        return "reconnect_required", 0, 0
    state = fence.get("state")
    if state in ("ready", "posting", "in_flight", "reconnect_required"):
        return state, generation, 0
    deadline = fence.get("deadline")
    if state == "cooldown_until" and type(deadline) in (float, int) and 0 < deadline < float("inf"):
        return state, generation, deadline
    return "reconnect_required", generation, 0


@dataclass(frozen=True)
class ProfileOAuthStore:
    """Only the named plugin's OAuth rows in the current profile; never inherited rows or API keys."""

    provider: str
    source: str
    base_url: str

    def require_owned(self) -> None:
        """Fail before starting sign-in if this profile shares its auth file."""
        if not owns_oauth_store():
            raise AuthError("Use a separate auth.json for this profile before signing in.",
                            provider=self.provider, code="oauth_store_shared")

    def add(self, *, label: str, access_token: str, refresh_token: str, expires_at_ms: int,
            priority: int | None = None) -> PooledCredential:
        """Save a completed sign-in, checking profile ownership again under the write lock."""
        from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, _next_priority
        from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store, _store_section
        from providers import get_provider_profile

        profile = get_provider_profile(self.provider)
        extra = {REFRESH_FENCE: {"state": "ready", "generation": 0}} if profile and profile.strict_refresh_fence else {}
        with _auth_store_lock():
            self.require_owned()
            store = _load_auth_store()
            pool = _store_section(store, "credential_pool")
            rows = self._rows(pool)
            old = [PooledCredential.from_dict(self.provider, row) for row in rows if isinstance(row, dict)]
            entry = PooledCredential(
                provider=self.provider, id=uuid.uuid4().hex[:12], label=label, auth_type=AUTH_TYPE_OAUTH,
                priority=_next_priority(old), source=self.source, base_url=self.base_url, access_token=access_token,
                refresh_token=refresh_token, expires_at_ms=expires_at_ms, extra=extra,
            )
            if priority is None:
                pool[self.provider] = [*rows, entry.to_dict()]
            else:
                index = max(0, min(priority, len(old)))
                old.sort(key=lambda row: row.priority)
                entry = replace(entry, priority=index)
                old.insert(index, entry)
                pool[self.provider] = [replace(row, priority=i).to_dict() for i, row in enumerate(old)]
            if not (store.get("active_provider") or "").strip():
                store["active_provider"] = self.provider
            _save_auth_store(store)
        return entry

    def _matches(self, row: Any) -> bool:
        return isinstance(row, dict) and row.get("source") == self.source and row.get("auth_type") == "oauth"

    def _rows(self, pool: dict[str, Any]) -> list[Any]:
        rows = pool.get(self.provider)
        return rows if isinstance(rows, list) else []

    def bearer_row_id(self, access_token: str, base_url: str) -> str | None:
        """Resolve an owned live bearer; raise if a matching row is unavailable or off route."""
        from agent.credential_pool import PooledCredential
        from hermes_cli.auth import _load_auth_store, _store_section

        if not access_token or not owns_oauth_store():
            return None
        pool = _store_section(_load_auth_store(), "credential_pool")
        for row in self._rows(pool):
            if not self._matches(row) or row.get("access_token") != access_token:
                continue
            entry = PooledCredential.from_dict(self.provider, row)
            if base_url.rstrip("/") != self.base_url or refresh_fence_state(entry)[0] not in ("ready", "cooldown_until") or (
                entry.last_status == "dead" or (entry.expires_at_ms or 0) <= time.time() * 1000
            ):
                raise AuthError("Refusing an unavailable or incorrectly routed OAuth credential.",
                                provider=self.provider, code="oauth_bearer_unavailable")
            return entry.id
        return None

    def detach(self, *, target: str | None = None, match_label: bool = True) -> tuple[str | None, ...]:
        """Remove owned grants atomically, returning the latest refresh tokens for optional revocation.

        A target matches its exact id first, otherwise a unique label when enabled. A missing
        refresh token is represented by None; tuple length is the number of detached grants.
        The caller must revoke outside the auth-store lock.
        """
        from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store, _store_section

        with _auth_store_lock(timeout_seconds=20):
            if not owns_oauth_store():
                return ()
            store = _load_auth_store()
            pool = _store_section(store, "credential_pool")
            rows = self._rows(pool)
            matches = [row for row in rows if self._matches(row)]
            if target:
                labels = [row for row in matches if row.get("label") == target] if match_label else []
                matches = [row for row in matches if row.get("id") == target] or (labels if len(labels) == 1 else [])
            if not matches:
                return ()
            pool[self.provider] = [row for row in rows if row not in matches]
            _save_auth_store(store)
        return tuple(token if isinstance(token := row.get("refresh_token") or row.get("revoke_refresh_token"), str)
                     else None for row in matches)
