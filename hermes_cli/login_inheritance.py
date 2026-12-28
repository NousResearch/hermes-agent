"""Whose login a named profile signs in with: its own, or the default profile's it reads through the
root fallback (``auth.read_credential_pool`` / ``auth._load_provider_state``)."""
from __future__ import annotations

import contextlib
import contextvars
import threading
from collections.abc import Iterator
from typing import Any, Optional

from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_cli.auth_store_paths import same_dir

# Shared-store key: an account's latest refresh, kept beside a different identity the store holds.
_SHARED_RENEWAL_KEY = "renewal"


_FETCHING_CONFIG: contextvars.ContextVar[bool] = contextvars.ContextVar("nous_login_fetches_config", default=False)


@contextlib.contextmanager
def login_that_fetches_config() -> Iterator[None]:
    """Resolve the Nous login Remote Config is fetched with: until that first fetch, no setting can be read."""
    token = _FETCHING_CONFIG.set(True)
    try:
        yield
    finally:
        _FETCHING_CONFIG.reset(token)


_HELD = threading.local()  # .setting: (home, inherits) while this thread holds a login-store lock


@contextlib.contextmanager
def login_setting_held() -> Iterator[None]:
    """Read ``auth.inherit_default_logins`` before a login-store lock is taken and keep it until the lock is
    released. A config read may wait for ``_CONFIG_LOCK``, whose holder can be waiting for this lock (Remote
    Config resolves its login inside a config save), or may itself refresh the login being locked."""
    from hermes_constants import get_hermes_home
    home, before = get_hermes_home(), getattr(_HELD, "setting", None)
    if before is not None and before[0] == home:
        yield
        return
    _HELD.setting = (home, inherits_default_logins())
    try:
        yield
    finally:
        _HELD.setting = before


def inherits_default_logins() -> bool:
    """False in a named profile whose config says ``auth.inherit_default_logins: false``: it signs in with its
    own logins only, never the default profile's ``auth.json`` or the shared Nous store. The default profile
    has nothing to inherit, so the key does nothing there and no config is read."""
    from hermes_constants import get_default_hermes_root, get_hermes_home
    if same_dir(get_hermes_home(), get_default_hermes_root()):
        return True
    held = getattr(_HELD, "setting", None)
    if held is not None and held[0] == get_hermes_home():
        return held[1]
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from utils import is_truthy_value
    try:
        auth_cfg = load_config_readonly().get("auth")
    except ConfigBackendUnavailable:
        if not _FETCHING_CONFIG.get():
            raise
        return True
    return not isinstance(auth_cfg, dict) or is_truthy_value(auth_cfg.get("inherit_default_logins"), True)


def same_nous_grant(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when *a* and *b* are provably rotations of one Portal grant: the access token's ``sid``
    (the refresh session, stable across rotation, new on every approval) is known and equal."""
    sid = _decode_jwt_claims(a.get("access_token")).get("sid")
    return sid not in (None, "") and sid == _decode_jwt_claims(b.get("access_token")).get("sid")


def may_use_shared_nous_login(shared: dict[str, Any], own: Optional[dict[str, Any]]) -> bool:
    """Whether this profile may read *shared*, the cross-profile Nous store. A profile that does not
    inherit the default profile's logins may only while its *own* login is the same grant, imported
    from there earlier: refresh tokens are single-use, so rotating that grant apart signs both out."""
    copies = (shared, shared.get(_SHARED_RENEWAL_KEY))
    return inherits_default_logins() or any(
        own is not None and isinstance(copy, dict) and same_nous_grant(copy, own) for copy in copies)


def store_holds_login(store: dict[str, Any], provider_id: str, *, pool: bool = True) -> bool:
    providers = store.get("providers")
    if isinstance(providers, dict) and isinstance(providers.get(provider_id), dict):
        return True
    rows = store.get("credential_pool")
    rows = rows.get(provider_id) if pool and isinstance(rows, dict) else None
    return isinstance(rows, list) and bool(rows)


def login_inherited_from_root(provider_id: str) -> bool:
    """True in a named profile whose ``auth.json`` holds nothing for *provider_id* while the default
    profile's does: the login it shows is root's, read through the root fallback
    (``read_credential_pool`` / ``_load_provider_state``). Root owns that login's lifecycle, so a
    disconnect here must neither delete it nor write a profile copy of root's rows (a copy shadows
    every later root change)."""
    from hermes_cli.auth import _global_auth_file_path, _load_auth_store, _load_global_auth_store, pool_is_per_profile

    if _global_auth_file_path() is None:
        return False

    return not store_holds_login(_load_auth_store(), provider_id) and store_holds_login(
        _load_global_auth_store(), provider_id, pool=not pool_is_per_profile(provider_id))


def reads_default_profile_login(provider_id: str) -> bool:
    """``login_inherited_from_root`` for a login the default profile really lends. A pool row that only
    names a source (``env:VAR``) carries no secret: this profile fills it from its own environment."""
    from agent.credential_persistence import is_borrowed_credential_source
    from hermes_cli.auth import read_credential_pool

    if not login_inherited_from_root(provider_id):
        return False
    rows = [row for row in read_credential_pool(provider_id) if isinstance(row, dict)]
    return not rows or any(not is_borrowed_credential_source(row.get("source"), provider_id) for row in rows)
