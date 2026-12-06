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
install login lacks). Each added account refreshes its rotating refresh token single-flight, under the
same per-account lock a sign-in saves it with; a refresh whose starting refresh token was replaced
meanwhile (a newer sign-in, possibly from another process) is dropped, never written over it.

The file also records, per Hermes home (profile), which account that profile's install login was at
its last read (``installs``): an install account that disappears (signed out, or now a different
person or team) is released like a removed added account unless something else here still holds it.

Async results land only while the identity they started with is still current (one rule for every
writer here): a refresh lands only on the refresh token it started from, and an install account's
listing only while that profile's install login is still the one it was listed with
(:attr:`Account.login`, compared with the login :func:`install_session` saw last); a listing that
started before a switch to another login changes nothing.

An added account belongs to the dashboard principal that added it (:mod:`hermes_cli.cloud_agents.owner`):
on a gateway with dashboard auth every read here sees only the current principal's added accounts.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Literal, Optional

import httpx

from hermes_cli import gateway_connections as store
from hermes_cli import ui_preferences
from hermes_cli.cloud_agents import owner
from hermes_cli.cloud_agents.portal import CLIENT_ID, CloudAgentsError, Session, signin_required, token_claims
from hermes_constants import get_hermes_home
from utils import atomic_json_write

STORE_NAME = "cloud_accounts.json"
_REFRESH_SKEW_S = 120.0
_TIMEOUT_S = 15.0
#: The org part of an install account id until a token claim or a listing names its team.
_UNKNOWN_ORG = "install"
_refresh_locks: dict[str, threading.Lock] = {}
_refresh_locks_guard = threading.Lock()
#: Per Hermes home: the install login :func:`install_session` saw last (None = signed out).
_install_logins: dict[str, Optional[str]] = {}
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
    #: The principal that added it (an added account on a gateway with dashboard auth), else None.
    owner: Optional[str] = None
    #: An install account's login identity (``sub|org claim``): its listings land only while the
    #: profile's install login is still this one (:func:`is_held`).
    login: Optional[str] = None

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "userId": self.user_id, "label": self.label, "org": self.org,
                "source": self.source}


def store_path() -> Path:
    return store.store_path().parent / STORE_NAME


def account_key(user_id: str, org_id: str) -> str:
    return f"{user_id}:{org_id}"


def _read_doc() -> dict:
    try:
        doc = json.loads(store_path().read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _read() -> dict[str, dict]:
    accounts = _read_doc().get("accounts")
    return {k: v for k, v in (accounts if isinstance(accounts, dict) else {}).items()
            if isinstance(v, dict) and v.get("accessToken")}


def _installs() -> dict[str, str]:
    installs = _read_doc().get("installs")
    return {k: v for k, v in (installs if isinstance(installs, dict) else {}).items() if isinstance(v, str)}


def _visible() -> dict[str, dict]:
    """The added accounts the current principal may see and use."""
    return {k: v for k, v in _read().items() if owner.may_use(v)}


def is_held(account: Account) -> bool:
    """Whether *account* is still this gateway's: an install one while the profile's install login
    is still the one it was listed with, an added one until it is signed out. Read under the
    registry lock by a listing about to save its rows."""
    if account.source == "install":
        with _refresh_locks_guard:
            return _install_logins.get(str(get_hermes_home())) == account.login
    return account.id in _read()


def _transact(fn) -> Any:
    """``fn(accounts, installs)`` under the store's directory lock; both are then written whole."""
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ui_preferences._store_lock(path):
        accounts, installs = _read(), _installs()
        result = fn(accounts, installs)
        atomic_json_write(path, {"version": 1, "accounts": accounts, "installs": installs}, mode=0o600)
    return result


def _change(fn) -> Any:
    return _transact(lambda accounts, _installs: fn(accounts))


def _added(record: dict) -> Account:
    return Account(id=record["id"], user_id=record["userId"], label=record.get("label"), org=record.get("org"),
                   source="added", portal=record["portal"], owner=record.get("owner"))


def save_added(record: dict, admit: Optional[Callable[[], ContextManager[bool]]] = None) -> Optional[Account]:
    """Store (or replace, same key) one added account: ``{id, userId, label, org, portal,
    accessToken, refreshToken, expiresAt}``, owned by the current principal (if any).

    *admit* is entered once this account's lock is held, never before: a caller's own lock is
    never held while a refresh of this account is waited on. A falsy answer stores nothing (None)."""
    who = owner.current()
    record = {**record, "owner": who} if who is not None else record
    with _lock_for(record["id"]), (admit() if admit else nullcontext(True)) as admitted:
        if not admitted:
            return None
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
    org_id = _org_id_claim(claims) or (org or {}).get("id") or _UNKNOWN_ORG
    label = next((claims[k] for k in ("email", "name") if isinstance(claims.get(k), str) and claims[k]), None)
    return Account(id=account_key(sub, org_id), user_id=sub, label=label, org=org, source="install", portal=portal,
                   login=f"{sub}|{_org_id_claim(claims) or ''}")


def install_session() -> Optional[tuple[Account, Session]]:
    """The install account and its bearer, under the caller's profile scope; None when signed out."""
    from hermes_cli.auth import AuthError, resolve_nous_access_token

    try:
        token = resolve_nous_access_token()
    except AuthError:
        token = ""
    portal = _install_portal() if token else ""
    account = _install_from_token(token, portal) if token else None
    with _refresh_locks_guard:
        _install_logins[str(get_hermes_home())] = account.login if account else None
    return (account, Session(token, portal)) if account else None


def install_signed_out() -> bool:
    """Whether this profile holds no Nous login at all (not merely one that failed to refresh)."""
    from hermes_cli.auth import get_provider_auth_state

    return not get_provider_auth_state("nous")


def settle_install(install: Optional[Account]) -> Optional[str]:
    """Record *install* (None = signed out) as this profile's install account; the account it
    replaces when nothing here still holds it (no added account, no other profile's install),
    which is then signed out of this gateway. An install account whose team is not known yet
    records nothing: its id is not final."""
    if install is not None and install.id == account_key(install.user_id, _UNKNOWN_ORG):
        return None
    home, now = str(get_hermes_home()), install.id if install else None
    if _installs().get(home) == now:
        return None

    def settle(accounts: dict[str, dict], installs: dict[str, str]) -> Optional[str]:
        if install is not None and not is_held(install):  # listed before a switch to another login
            return None
        before = installs.pop(home, None)
        if now is not None:
            installs[home] = now
        return before if before and before != now and before not in accounts and before not in installs.values() else None
    return _transact(settle)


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
            started, fresh = record["refreshToken"], _refresh(record)

            # Lands only on the record it started from: a newer sign-in (or a removal) wins.
            def land(accounts: dict[str, dict]) -> Optional[dict]:
                current = accounts.get(account_id)
                if current is not None and current.get("refreshToken") == started:
                    accounts[account_id] = current = fresh
                return current
            record = _change(land)
            if record is None:
                raise CloudAgentsError("No such Nous account here.", 404, "unknown_account")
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
