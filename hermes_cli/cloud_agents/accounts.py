"""The Nous account this gateway lists Hermes Cloud machines for: this install's own Nous login.

The install account is the DEFAULT profile's model-provider sign-in (``resolve_nous_access_token()``
under :func:`default_scope`): the Nous sign-in is global by design (one shared grant every profile
mirrors through ``auth_nous``'s shared store), so Cloud machines are read once for the whole Hermes,
never per request profile; every caller binds :func:`default_scope` (the ``/api/cloud/*`` routes and
the relay's machine passes). It is never removed here (that is ``hermes auth logout nous``).
An account is one person in one team: key ``{sub}:{org id}``.

``<root>/cloud_install_accounts.json`` (beside the shared gateway-connections store, the ROOT home,
mode 0600, replaced whole by temp + rename under the store's directory lock) records, per Hermes
home (profile), which account that profile's install login was at its last read: an install
account that disappears (signed out, or now a different person or team) lets go of its rows unless
another profile's install login still holds it.

Async results land only while the identity they started with is still current: an install
account's listing lands only while that profile's install login is still the one it was listed
with (:attr:`Account.login`, compared with the login :func:`install_session` saw last); a listing
that started before a switch to another login changes nothing.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

from hermes_cli import auth as _auth
from hermes_cli.auth_nous import _scope_values
from hermes_cli import gateway_connections as store
from hermes_cli import ui_preferences
from hermes_cli.web_server_profiles import _config_profile_scope
from hermes_cli.cloud_agents.portal import CloudAgentsError, Session, signin_required, token_claims
from hermes_constants import get_hermes_home, hermes_home_key
from utils import atomic_json_write

STORE_NAME = "cloud_install_accounts.json"
#: The org part of an install account id until a token claim or a listing names its team.
_UNKNOWN_ORG = "install"
_logins_lock = threading.Lock()
#: Per Hermes home: the install login :func:`install_session` saw last (None = signed out).
_install_logins: dict[str, Optional[str]] = {}
#: Install sign-ins whose token carries no org claim: the org their latest listing named, by ``sub``.
_install_orgs: dict[str, dict] = {}

Source = Literal["install"]


@dataclass(frozen=True)
class Account:
    id: str
    user_id: str
    label: Optional[str]
    org: Optional[dict]
    source: Source
    portal: str
    #: The login identity (``sub|org claim``): its listings land only while the profile's install
    #: login is still this one (:func:`is_held`).
    login: Optional[str] = None
    org_claim: Optional[str] = None

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "userId": self.user_id, "label": self.label, "org": self.org,
                "source": self.source}


def default_scope():
    """The default profile's home and secret scope, whatever profile the caller is bound to."""
    return _config_profile_scope("default")


def store_path() -> Path:
    return store.store_path().parent / STORE_NAME


def account_key(user_id: str, org_id: str) -> str:
    return f"{user_id}:{org_id}"


def _doc() -> dict[str, Any]:
    try:
        doc = json.loads(store_path().read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _installs(doc: Optional[dict[str, Any]] = None) -> dict[str, str]:
    installs = (doc if doc is not None else _doc()).get("installs")
    return {k: v for k, v in (installs if isinstance(installs, dict) else {}).items() if isinstance(v, str)}


def _self_labels(doc: Optional[dict[str, Any]] = None) -> dict[str, str]:
    labels = (doc if doc is not None else _doc()).get("selfLabels")
    return {k: v for k, v in (labels if isinstance(labels, dict) else {}).items()
            if isinstance(k, str) and isinstance(v, str) and v}


def self_label(account_id: str) -> Optional[str]:
    """The Cloud machine name auto-applied to *account_id*'s ``local`` row, if still recorded."""
    return _self_labels().get(account_id)


def remember_self_label(account_id: str, label: str) -> None:
    """Record *label* as the auto-applied self label for *account_id* (survives restarts)."""
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ui_preferences._store_lock(path):
        doc = _doc()
        atomic_json_write(path, {**doc, "version": 1,
                                 "selfLabels": {**_self_labels(doc), account_id: label}}, mode=0o600)


def forget_self_label(account_id: str) -> Optional[str]:
    """Drop and return *account_id*'s auto-applied label (a sign-out restored the default)."""
    path = store_path()
    if not path.exists():
        return None
    with ui_preferences._store_lock(path):
        doc = _doc()
        labels = _self_labels(doc)
        applied = labels.pop(account_id, None)
        if applied is None:
            return None
        atomic_json_write(path, {**doc, "version": 1, "selfLabels": labels}, mode=0o600)
    return applied


def is_held(account: Account) -> bool:
    """Whether *account* is still this profile's install login (the one it was listed with). Read
    under the registry lock by a listing about to save its rows."""
    with _logins_lock:
        return _install_logins.get(str(get_hermes_home())) == account.login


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


def listed_id(account: Account) -> str:
    """*account*'s id once a listing has named its team (an install token may carry no org claim)."""
    if account.org_claim:
        return account.id
    org = _install_orgs.get(account.user_id)
    return account_key(account.user_id, org["id"]) if org and org.get("id") else account.id


def _recorded_install_org_id(sub: str) -> Optional[str]:
    recorded = _installs().get(str(get_hermes_home()))
    prefix = f"{sub}:"
    if not recorded or not recorded.startswith(prefix):
        return None
    org_id = recorded[len(prefix):]
    return org_id if org_id and org_id != _UNKNOWN_ORG else None


def _install_from_token(token: str, portal: str) -> Optional[Account]:
    claims = token_claims(token)
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        return None
    claim = _org_id_claim(claims)
    org = _install_orgs.get(sub)
    if claim and org and org.get("id") != claim:
        org = None
    org_id = claim or (org or {}).get("id") or _recorded_install_org_id(sub) or _UNKNOWN_ORG
    label = next((claims[k] for k in ("email", "name") if isinstance(claims.get(k), str) and claims[k]), None)
    return Account(id=account_key(sub, org_id), user_id=sub, label=label, org=org, source="install", portal=portal,
                   login=f"{sub}|{claim or ''}", org_claim=claim)


def install_session(*, fresh: bool = False) -> Optional[tuple[Account, Session]]:
    """The install account and its bearer, under the caller's profile scope; None when signed out."""
    if fresh:
        with _auth._RESOLVE_TOKEN_CACHE_LOCK:
            _auth._RESOLVE_TOKEN_CACHE.pop(hermes_home_key(), None)
    try:
        token = _auth.resolve_nous_access_token()
    except _auth.AuthError:
        token = ""
    portal = _install_portal() if token else ""
    account = _install_from_token(token, portal) if token else None
    with _logins_lock:
        _install_logins[str(get_hermes_home())] = account.login if account else None
    return (account, Session(token, portal, _grant(account.login or account.id, token))) if account else None


def _grant(login: str, token: str) -> str:
    """*login*'s grant: when it was approved (``grant_obtained_at``, which a refresh never rewrites)
    and the scopes its token carries, the persisted grant's and the token's own claims (the union
    ``_nous_invoke_jwt_status`` reads), since a refresh may add a scope it asks for."""
    claims = token_claims(token)
    state = _auth.get_provider_auth_state("nous") or {}
    scopes = _scope_values(state.get("scope")) | _scope_values(claims.get("scope")) | _scope_values(claims.get("scp"))
    return f"{login}|{state.get('grant_obtained_at') or ''}|{' '.join(sorted(scopes))}"


def install_signed_out() -> bool:
    """Whether this profile holds no Nous login at all (not merely one that failed to refresh)."""
    from hermes_cli.auth import get_provider_auth_state

    return not get_provider_auth_state("nous")


def settle_install(install: Optional[Account]) -> Optional[str]:
    """Record *install* (None = signed out) as this profile's install account; the account it
    replaces when no other profile's install login still holds it, which then lets go of its rows.
    An install account whose team is not known yet records nothing: its id is not final."""
    if install is not None and install.id == account_key(install.user_id, _UNKNOWN_ORG):
        return None
    home, now = str(get_hermes_home()), install.id if install else None
    if install is None:
        # Clear the live login marker before any early return so an in-flight relist fails is_held()
        # instead of resurrecting signed-out rows or self-labels once its portal call returns.
        with _logins_lock:
            _install_logins[home] = None
        with _auth._RESOLVE_TOKEN_CACHE_LOCK:
            _auth._RESOLVE_TOKEN_CACHE.pop(hermes_home_key(), None)
    if install is not None and _installs().get(home) == now:
        return None
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ui_preferences._store_lock(path):
        if install is not None and not is_held(install):  # listed before a switch to another login
            return None
        doc = _doc()
        installs = _installs(doc)
        if installs.get(home) == now:
            return None
        before = installs.pop(home, None)
        if now is not None:
            installs[home] = now
        atomic_json_write(path, {**doc, "version": 1, "installs": installs}, mode=0o600)
    return before if before and before != now and before not in installs.values() else None


def sessions(*, fresh: bool = False) -> list[tuple[Account, Session]]:
    """The install account with its bearer; empty when this profile is signed out of Nous."""
    install = install_session(fresh=fresh)
    return [install] if install else []


def session_for(account_id: Optional[str]) -> tuple[Account, Session]:
    """The install account and its bearer. *account_id* (a row's or the snapshot's id), when
    given, must name it: any other account is not this gateway's (404 ``unknown_account``)."""
    install = install_session()
    if install is None:
        raise signin_required("Sign in to Nous Portal first.")
    if account_id and install[0].id != account_id:
        raise CloudAgentsError("No such Nous account here.", 404, "unknown_account")
    return install


def reset() -> None:
    """Clear in-process install login and org caches."""
    with _logins_lock:
        _install_logins.clear()
        _install_orgs.clear()
