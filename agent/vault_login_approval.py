"""Login-fill approval for ``browser_vault``: which saved logins ask before they fill, and the time-limited
grants an approval leaves behind. No secret ever passes through here: grants and audit lines carry the vault
handle, its label, the page origin and timestamps only.

Policy (``vault:`` in config.yaml, read on every fill so edits apply without a restart):

* ``confirm_logins``: sites (``bank.example`` also covers its subdomains) or ``"*"`` (every login).
* ``login_grant_days``: an "Always" answer allows that login on that origin for this many days, so an
  unattended run (cron) can reuse it; ``0`` offers only once/deny.

Grants live in ``<HERMES_HOME>/vault/login_grants.json`` (0600, written under the vault directory lock) and
every decision appends one line to ``login_audit.jsonl`` beside it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Optional
from urllib.parse import urlsplit

from agent.vault_store import VaultError, VaultStore, normalize_origin
from utils import atomic_json_write

EVERY_LOGIN = "*"
GRANTS_FILE = "login_grants.json"
AUDIT_FILE = "login_audit.jsonl"
_GRANTS_VERSION = 1


class LoginApprovalConfigError(VaultError):
    """``vault.confirm_logins`` / ``vault.login_grant_days`` hold a value that cannot be enforced."""


def parse_site(entry: str) -> str:
    """Normalize one ``confirm_logins`` entry: ``"*"``, or the ``scheme://host[:port]`` origin of a bare host
    or URL (``bank.example`` → ``https://bank.example``). Raises :class:`LoginApprovalConfigError`."""
    if not isinstance(entry, str) or not entry.strip():
        raise LoginApprovalConfigError(f"vault.confirm_logins: expected a site like bank.example, got {entry!r}")
    value = entry.strip()
    if value == EVERY_LOGIN:
        return value
    try:
        origin = normalize_origin(value if "://" in value else f"https://{value}")
    except VaultError as exc:
        raise LoginApprovalConfigError(f"vault.confirm_logins: {entry!r} is not a site ({exc})") from exc
    host = urlsplit(origin).hostname
    if not host or " " in host or ("." not in host and host != "localhost"):
        raise LoginApprovalConfigError(f"vault.confirm_logins: {entry!r} is not a site")
    return origin


def _host(origin: str) -> str:
    host = urlsplit(origin).hostname
    if not host:
        raise LoginApprovalConfigError(f"not an origin: {origin!r}")
    return host


@dataclass(frozen=True)
class LoginApprovalPolicy:
    sites: tuple[str, ...]  # normalized by parse_site
    grant_days: int

    @classmethod
    def from_vault_config(cls, section: dict[str, Any]) -> LoginApprovalPolicy:
        """Validate the ``vault:`` section. An unenforceable value raises rather than silently not asking."""
        listed = section["confirm_logins"]
        if not isinstance(listed, list):
            raise LoginApprovalConfigError(
                f"vault.confirm_logins must be a list of sites (or [\"*\"]), got {type(listed).__name__}")
        days = section["login_grant_days"]
        if isinstance(days, bool) or not isinstance(days, int) or days < 0:
            raise LoginApprovalConfigError(f"vault.login_grant_days must be a whole number >= 0, got {days!r}")
        return cls(sites=tuple(dict.fromkeys(parse_site(e) for e in listed)), grant_days=days)

    def needs_approval(self, origins: Iterable[str]) -> bool:
        """True when any of *origins* (the page and the item's bound origins) is a listed site or a
        subdomain of one. Scheme and port are ignored: over-asking is the safe side."""
        if EVERY_LOGIN in self.sites:
            return True
        wanted = {_host(site) for site in self.sites}
        for origin in origins:
            host = _host(origin)
            if any(host == w or host.endswith("." + w) for w in wanted):
                return True
        return False


def load_policy() -> LoginApprovalPolicy:
    from hermes_cli.config import load_config_readonly

    return LoginApprovalPolicy.from_vault_config(load_config_readonly()["vault"])


@dataclass(frozen=True)
class LoginGrant:
    handle: str
    origin: str
    label: str
    granted_at: datetime
    expires_at: datetime

    def to_json(self) -> dict[str, str]:
        return {"handle": self.handle, "origin": self.origin, "label": self.label,
                "granted_at": self.granted_at.isoformat(), "expires_at": self.expires_at.isoformat()}

    @classmethod
    def from_json(cls, raw: dict[str, str]) -> LoginGrant:
        return cls(handle=raw["handle"], origin=raw["origin"], label=raw["label"],
                   granted_at=datetime.fromisoformat(raw["granted_at"]),
                   expires_at=datetime.fromisoformat(raw["expires_at"]))


def _now() -> datetime:
    return datetime.now(UTC)


class LoginGrants:
    """Time-limited "allow this saved login on this origin" grants, keyed by (handle, origin). A grant never
    covers another origin, even one the same password-manager item is bound to."""

    def __init__(self, store: Optional[VaultStore] = None):
        self._store = store or VaultStore()
        self._path = self._store.base_dir / GRANTS_FILE
        self._audit_path = self._store.base_dir / AUDIT_FILE

    def _read(self) -> list[LoginGrant]:
        if not self._path.exists():
            return []
        data = json.loads(self._path.read_text(encoding="utf-8-sig"))
        if data.get("version") != _GRANTS_VERSION:
            raise VaultError(f"{self._path}: unsupported login grants version {data.get('version')!r}")
        return [LoginGrant.from_json(g) for g in data["grants"]]

    def _write(self, grants: list[LoginGrant]) -> None:
        atomic_json_write(self._path, {"version": _GRANTS_VERSION, "grants": [g.to_json() for g in grants]},
                          mode=0o600, fsync_dir=True)

    def active(self, now: Optional[datetime] = None) -> list[LoginGrant]:
        now = now or _now()
        with self._store.directory_lock():
            return [g for g in self._read() if g.expires_at > now]

    def is_granted(self, handle: str, origin: str, now: Optional[datetime] = None) -> bool:
        return any(g.handle == handle and g.origin == origin for g in self.active(now))

    def grant(self, handle: str, origin: str, label: str, days: int, now: Optional[datetime] = None) -> LoginGrant:
        if days <= 0:
            raise ValueError(f"a login grant needs days > 0, got {days}")
        now = now or _now()
        new = LoginGrant(handle=handle, origin=origin, label=label, granted_at=now,
                         expires_at=now + timedelta(days=days))
        with self._store.directory_lock():
            # Expired grants are dropped on every write, so the file never grows past the live set.
            kept = [g for g in self._read() if g.expires_at > now and (g.handle, g.origin) != (handle, origin)]
            self._write([*kept, new])
        return new

    def revoke(self, *, site: Optional[str] = None, handle: Optional[str] = None) -> list[LoginGrant]:
        """Remove grants on *site* (subdomains included) and/or for *handle*; neither = all. Returns them."""
        wanted = _host(parse_site(site)) if site and site != EVERY_LOGIN else None

        def matches(g: LoginGrant) -> bool:
            host = _host(g.origin)
            return ((wanted is None or host == wanted or host.endswith("." + wanted))
                    and (handle is None or g.handle == handle))

        with self._store.directory_lock():
            grants = self._read()
            removed = [g for g in grants if matches(g)]
            if removed:
                self._write([g for g in grants if not matches(g)])
        return removed

    def audit(self, decision: str, *, handle: str, origin: str, label: str, session: str = "") -> None:
        """Append one decision line; never a secret or the login identifier."""
        line = json.dumps({"ts": _now().isoformat(), "decision": decision, "handle": handle, "origin": origin,
                           "label": label, "session": session}, ensure_ascii=False)
        with self._store.directory_lock():
            new = not self._audit_path.exists()
            with open(self._audit_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if new:
                self._audit_path.chmod(0o600)

    def audit_tail(self, n: int) -> list[dict[str, str]]:
        if not self._audit_path.exists():
            return []
        lines = self._audit_path.read_text(encoding="utf-8-sig").splitlines()
        return [json.loads(line) for line in lines[-n:]]
