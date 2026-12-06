"""The Nous accounts this gateway lists Hermes Cloud machines for.

- ``install``: this install's own Nous login (``resolve_nous_access_token()``, the model-provider
  sign-in of the request's profile). Never removed here (that is ``hermes auth logout nous``).
- ``added``: extra device-code logins (client ``hermes-cli``) added from the Machines page, kept in
  ``<root>/cloud_accounts.json`` beside the shared gateway-connections store (the ROOT home, never a
  profile's), mode 0600, replaced whole by temp + rename under the store's directory lock. They never
  touch ``providers.nous`` in ``auth.json``.

An account is one person in one team: key ``{sub}:{org id}``. A second sign-in to the same key
replaces that account's tokens. An added account whose key is the install account's is shown once,
as the install account, whose calls then carry the added sign-in's bearer (it may hold the Cloud scope the
install login lacks). Each added account refreshes its rotating refresh token single-flight.

An added account belongs to the dashboard principal that added it (:mod:`hermes_cli.cloud_agents.owner`):
on a gateway with dashboard auth every read here sees only the current principal's added accounts.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import httpx

from hermes_cli import gateway_connections as store
from hermes_cli import ui_preferences
from hermes_cli.cloud_agents import owner
from hermes_cli.cloud_agents.portal import CLIENT_ID, CloudAgentsError, Session, signin_required, token_claims
from utils import atomic_json_write

STORE_NAME = "cloud_accounts.json"
_REFRESH_SKEW_S = 120.0
_TIMEOUT_S = 15.0
_refresh_locks: dict[str, threading.Lock] = {}
_refresh_locks_guard = threading.Lock()
#: Install sign-ins whose token carries no org claim: the org their latest listing named, by ``sub``.
_install_orgs: dict[str, dict] = {}

Source = Literal["install", "added"]


@dataclass(frozen=True)
class Account:
    id: str
    user_id: str
    label: Optional[str]
    org: Optional[dict]
    source: Source
    portal: str

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "userId": self.user_id, "label": self.label, "org": self.org,
                "source": self.source}


def store_path() -> Path:
    return store.store_path().parent / STORE_NAME


def account_key(user_id: str, org_id: str) -> str:
    return f"{user_id}:{org_id}"


def _read() -> dict[str, dict]:
    try:
        doc = json.loads(store_path().read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, ValueError):
        return {}
    accounts = doc.get("accounts") if isinstance(doc, dict) else None
    return {k: v for k, v in (accounts or {}).items() if isinstance(v, dict) and v.get("accessToken")}


def _visible() -> dict[str, dict]:
    """The added accounts the current principal may see and use."""
    return {k: v for k, v in _read().items() if owner.may_use(v)}


def is_held(account: Account) -> bool:
    """Whether *account* is still this gateway's (the install one always is; an added one until
    it is signed out). Read under the registry lock by a listing about to save its rows."""
    return account.source == "install" or account.id in _read()


def owned_elsewhere(account_id: str) -> bool:
    """An added account this gateway holds for another principal than the current one."""
    record = _read().get(account_id)
    return record is not None and not owner.may_use(record)


def _write(accounts: dict[str, dict]) -> None:
    atomic_json_write(store_path(), {"version": 1, "accounts": accounts}, mode=0o600)


def _change(fn) -> Any:
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ui_preferences._store_lock(path):
        accounts = _read()
        result = fn(accounts)
        _write(accounts)
    return result


def _added(record: dict) -> Account:
    return Account(id=record["id"], user_id=record["userId"], label=record.get("label"), org=record.get("org"),
                   source="added", portal=record["portal"])


def save_added(record: dict) -> Account:
    """Store (or replace, same key) one added account: ``{id, userId, label, org, portal,
    accessToken, refreshToken, expiresAt}``, owned by the current principal (if any)."""
    who = owner.current()
    record = {**record, "owner": who} if who is not None else record
    _change(lambda accounts: accounts.__setitem__(record["id"], record))
    return _added(record)


def forget_added(account_id: str) -> Optional[dict]:
    """Remove an added account the current principal may use; None when there is none."""
    def forget(accounts: dict[str, dict]) -> Optional[dict]:
        record = accounts.get(account_id)
        return accounts.pop(account_id) if record is not None and owner.may_use(record) else None
    return _change(forget)


def added_accounts() -> list[Account]:
    return [_added(r) for r in _visible().values()]


def _install_portal() -> str:
    from hermes_cli.auth import get_provider_auth_state
    from hermes_cli.auth_nous import _nous_portal_base_url

    return _nous_portal_base_url(get_provider_auth_state("nous") or {})


def portal_base_url() -> str:
    return _install_portal()


def _org_id_claim(claims: dict) -> Optional[str]:
    value = claims.get("org_id") or claims.get("org")
    return value if isinstance(value, str) and value else None


def remember_install_org(user_id: str, org: Optional[dict]) -> None:
    if org:
        _install_orgs[user_id] = org


def _install_from_token(token: str, portal: str) -> Optional[Account]:
    claims = token_claims(token)
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        return None
    org = _install_orgs.get(sub)
    org_id = _org_id_claim(claims) or (org or {}).get("id") or "install"
    label = next((claims[k] for k in ("email", "name") if isinstance(claims.get(k), str) and claims[k]), None)
    return Account(id=account_key(sub, org_id), user_id=sub, label=label, org=org, source="install", portal=portal)


def install_session() -> Optional[tuple[Account, Session]]:
    """The install account and its bearer, under the caller's profile scope; None when signed out."""
    from hermes_cli.auth import AuthError, resolve_nous_access_token

    try:
        token = resolve_nous_access_token()
    except AuthError:
        return None
    portal = _install_portal()
    account = _install_from_token(token, portal)
    return (account, Session(token, portal)) if account else None


def _expired(record: dict) -> bool:
    expires = record.get("expiresAt")
    return not isinstance(expires, (int, float)) or expires - _REFRESH_SKEW_S <= time.time()


def _lock_for(account_id: str) -> threading.Lock:
    with _refresh_locks_guard:
        return _refresh_locks.setdefault(account_id, threading.Lock())


def _refresh(record: dict) -> dict:
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_constants import DEFAULT_NOUS_SCOPE, NOUS_CLOUD_AGENTS_MANAGE_SCOPE
    from hermes_cli.auth_nous import _refresh_access_token, _scope_values

    # An added account is an explicit sign-in to manage machines: its refresh asks for the Cloud scope
    # when the last grant lacked it, on any host (the install login's rule is auth_nous.nous_refresh_scope).
    granted = record.get("scope")
    scope = (None if NOUS_CLOUD_AGENTS_MANAGE_SCOPE in _scope_values(granted)
             else f"{granted or DEFAULT_NOUS_SCOPE} {NOUS_CLOUD_AGENTS_MANAGE_SCOPE}")
    try:
        with httpx.Client(timeout=_TIMEOUT_S) as client:
            token = _refresh_access_token(client=client, portal_base_url=record["portal"], client_id=CLIENT_ID,
                                          refresh_token=record["refreshToken"], scope=scope)
    except (AuthError, httpx.HTTPError) as exc:
        if getattr(exc, "retryable", False) or isinstance(exc, httpx.HTTPError):
            raise CloudAgentsError(f"Could not reach Nous Portal: {exc}", 502, "portal_unreachable") from None
        raise signin_required(f"The sign-in for {record.get('label') or record['id']} has expired. "
                              "Sign in again.") from None
    return {**record, "accessToken": token["access_token"],
            "refreshToken": token.get("refresh_token") or record["refreshToken"],
            "scope": token.get("scope") or granted, "expiresAt": time.time() + float(token.get("expires_in") or 900)}


def added_session(account_id: str) -> Session:
    """An added account's bearer, refreshed (one refresh at a time per account) near expiry."""
    with _lock_for(account_id):
        record = _visible().get(account_id)
        if record is None:
            raise CloudAgentsError("No such Nous account here.", 404, "unknown_account")
        if _expired(record) and record.get("refreshToken"):
            record = _refresh(record)
            _change(lambda accounts: accounts.__setitem__(account_id, record) if account_id in accounts else None)
        return Session(record["accessToken"], record["portal"])


def sessions() -> list[tuple[Account, Optional[Session]]]:
    """Every account: the install one (with its bearer) first, then the added ones not equal to it
    (bearer resolved later, :func:`added_session`)."""
    install = install_session()
    if install and install[0].id in _visible():
        install = (install[0], None)  # resolved later to the added sign-in's bearer, as in session_for
    out: list[tuple[Account, Optional[Session]]] = [install] if install else []
    seen = {install[0].id} if install else set()
    out.extend((a, None) for a in added_accounts() if a.id not in seen)
    return out


def session_for(account_id: Optional[str]) -> tuple[Account, Session]:
    """*account_id*'s account and bearer; None/empty = the install account."""
    install = install_session()
    if not account_id or (install and install[0].id == account_id):
        if install is None:
            raise signin_required("Sign in to Nous Portal first.")
        # A Machines-page sign-in to the install's own account (Connect) is the one that may hold the
        # Cloud scope (a Hermes Cloud machine's install login never asks for it): it carries the calls.
        return (install[0], added_session(install[0].id)) if install[0].id in _visible() else install
    account = next((a for a in added_accounts() if a.id == account_id), None)
    if account is None:
        raise CloudAgentsError("No such Nous account here.", 404, "unknown_account")
    return account, added_session(account_id)
