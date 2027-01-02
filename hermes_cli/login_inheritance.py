"""Whose login a named profile signs in with: its own, or the default profile's it reads through the
root fallback (``auth.read_credential_pool`` / ``auth._load_provider_state``)."""
from __future__ import annotations

import contextlib
import json
import re
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_cli.auth_store_paths import same_dir
from hermes_cli.auth_store_read import read_store_text

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential

# Shared-store key: an account's latest refresh, kept beside a different identity the store holds.
_SHARED_RENEWAL_KEY = "renewal"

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
    from hermes_cli.config_read_errors import FailedConfigRead
    from utils import is_truthy_value
    try:
        cfg = load_config_readonly()
    except ConfigBackendUnavailable as exc:
        if not exc.reentered:
            raise
        return True  # this login fetches the config: until that first fetch, no setting can be read
    if isinstance(cfg, FailedConfigRead) and _broken_config_may_opt_out(on_unreadable=cfg.fallback == "defaults"):
        return False
    auth_cfg = cfg.get("auth")
    return not isinstance(auth_cfg, dict) or is_truthy_value(auth_cfg.get("inherit_default_logins"), True)


def _broken_config_may_opt_out(*, on_unreadable: bool) -> bool:
    """Whether a config.yaml that was replaced by the defaults or the last good config may have turned inheritance
    off: its text gives the key a value other than true. A broken file that never set the key changes nothing.
    *on_unreadable*: the answer for a file that cannot be read; with a last good config, that one decides."""
    from hermes_cli.config import get_config_path
    from utils import is_truthy_value
    try:
        # The parsed config is lost: only the text can still say the key was set.
        raw = get_config_path().read_bytes()  # config-reader: ok — text of a broken file
    except OSError:
        return on_unreadable
    # The loader reads UTF-8 only, so a file a Windows editor saved as UTF-16 ends up here even when its YAML is valid.
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = raw.decode(encoding, errors="replace").replace("\r", "\n")
    values = re.findall(r"""^[^#\n]*\binherit_default_logins["']?[ \t]*:[ \t]*["']?([^\s"',}#]+)""", text, re.MULTILINE)
    return any(not is_truthy_value(value) for value in values)


def root_auth_file_path() -> Optional[Path]:
    """The default profile's auth.json, None in the default profile itself. It ignores
    ``auth.inherit_default_logins``: to read or borrow a login, ask ``auth._global_auth_file_path``."""
    from hermes_constants import get_default_hermes_root, get_hermes_home
    try:
        root = get_default_hermes_root()
    except (OSError, RuntimeError):  # no home directory can be determined
        return None
    return None if same_dir(get_hermes_home(), root) else root / "auth.json"


def same_nous_grant(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when *a* and *b* are provably rotations of one Portal grant: the access token's ``sid``
    (the refresh session, stable across rotation, new on every approval) is known and equal."""
    sid = _decode_jwt_claims(a.get("access_token")).get("sid")
    return sid not in (None, "") and sid == _decode_jwt_claims(b.get("access_token")).get("sid")


def _nous_identity(state: dict[str, Any]) -> tuple[str, Any]:
    """Who a Nous state is: the guest's ``anon_`` credential, else the account's JWT subject (which,
    unlike the refresh token, survives a refresh). A login the Portal refused has no token left: it is
    still the account recorded at that point, so the profile never goes on as (and bills) another one."""
    from hermes_cli.anon_auth import is_guest_state
    if is_guest_state(state):
        return "guest", state.get("anon_token")
    refused = state.get("last_auth_error")
    if not state.get("access_token") and isinstance(refused, dict):
        return "account", refused.get("account")
    return "account", _decode_jwt_claims(state.get("access_token")).get("sub")


def may_use_shared_nous_login(shared: dict[str, Any], own: Optional[dict[str, Any]], *, publishing: bool = False) -> bool:
    """Whether this profile may read *shared*, the cross-profile Nous store. A profile that does not
    inherit the default profile's logins may only while its *own* login is the same grant, imported
    from there earlier: refresh tokens are single-use, so rotating that grant apart signs both out.
    *publishing*: to put *own* beside what the store holds, also while the default profile holds that grant."""
    copies = (shared, shared.get(_SHARED_RENEWAL_KEY))
    return inherits_default_logins() or (own is not None and (any(
        isinstance(copy, dict) and same_nous_grant(copy, own) for copy in copies) or (
            publishing and _default_profile_holds(own))))


def may_publish_nous_login(own: dict[str, Any]) -> bool:
    """Whether this profile may put *own* in a shared Nous store that holds no login it may use."""
    return inherits_default_logins() or _default_profile_holds(own)


def _default_profile_holds(own: dict[str, Any]) -> bool:
    """Whether the default profile is signed in to Nous with the same grant as *own*."""
    from hermes_cli.auth import _provider_state_in
    path = root_auth_file_path()
    try:
        store = json.loads(read_store_text(path)) if path is not None and path.is_file() else {}
    except (OSError, ValueError):
        return False
    state = _provider_state_in(store, "nous") if isinstance(store, dict) else None
    return state is not None and same_nous_grant(state, own)


def clear_shared_nous_login(path: Path, rejected: Optional[dict[str, Any]]) -> None:
    """Remove the shared Nous store at *path* (a logout, which a profile on its own logins does not extend to it).
    With *rejected*, a login the Portal refused, take only that one out and leave every other login and a newer
    rotation of it. Caller holds the shared lock."""
    from hermes_cli.auth import _save_private_json
    if rejected is None:
        if inherits_default_logins():
            path.unlink(missing_ok=True)
        return
    if not path.is_file():
        return
    shared, token = json.loads(read_store_text(path)), rejected.get("refresh_token")

    def dead(copy: Any) -> bool:
        return isinstance(copy, dict) and bool(token) and copy.get("refresh_token") == token
    renewal = shared.get(_SHARED_RENEWAL_KEY)
    if dead(shared):
        # An account kept beside it takes its place, as that account's next refresh would do in an empty store.
        kept = {**renewal, "_schema": 1, "updated_at": shared.get("updated_at")} if isinstance(
            renewal, dict) and not dead(renewal) else None
    elif dead(renewal):
        kept = {key: value for key, value in shared.items() if key != _SHARED_RENEWAL_KEY}
    else:
        return
    if kept is None:
        path.unlink(missing_ok=True)
    else:
        _save_private_json(path, kept, sort_keys=True)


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


def profile_inherits_login(
    home: str | Path, provider_id: str, *, require_root: bool = True
) -> bool:
    """Whether the profile at ``home`` shows the default profile's *provider_id* login.

    *require_root*: also require root to still hold the login. An ``ABSENT`` withdrawal drops
    that entry, so a profile that borrows it is matched by its own empty store instead.
    """
    from agent.runtime_scope import bind_profile_scope

    slug = (provider_id or "").strip().lower()
    if slug == "anthropic" and (Path(home) / ".anthropic_oauth.json").is_file():
        return False
    try:
        with bind_profile_scope(home, hydrate_secrets=False, defer_terminal=True):
            if require_root:
                return inherits_health_login(slug)
            from hermes_cli.auth import _global_auth_file_path, _load_auth_store, pool_is_per_profile

            return (
                _global_auth_file_path() is not None
                and not pool_is_per_profile(slug)
                and not store_holds_login(_load_auth_store(), slug)
            )
    except SystemExit as exc:
        from hermes_cli.config_backend import ConfigBackendUnavailable

        if not isinstance(exc, ConfigBackendUnavailable):
            raise
        return False
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def lent_row_ids(provider_id: str, entries: list[PooledCredential], read: Mapping[str, str]) -> frozenset[str]:
    """Ids of the pool *entries* that are the default profile's, in a profile whose store has no rows for
    *provider_id*. *read*: row id -> token as read through the root fallback, before this profile's own sources
    were added. A row that names a source (``env:VAR``) is filled from this profile's environment, so it is its own.
    So is a row with the token of this profile's ``providers.<id>`` login: an earlier load may have written that
    token into the default profile's row, which then reads back as if it were lent."""
    from agent.credential_persistence import is_borrowed_credential_source
    from hermes_cli.auth import _auth_file_path, _load_auth_store, _load_provider_state_with_source
    state, source = _load_provider_state_with_source(_load_auth_store(), provider_id)
    seeded_from_root = source is not None and source != _auth_file_path()
    tokens = state.get("tokens") if state is not None else None
    signed_in = (tokens if isinstance(tokens, dict) else state or {}).get("access_token")
    return frozenset(
        entry.id for entry in entries if not is_borrowed_credential_source(entry.source, provider_id)
        and (seeded_from_root or (
            entry.id in read and read[entry.id] == entry.access_token and entry.access_token != signed_in)))


def reads_default_profile_login(provider_id: str) -> bool:
    """Whether the login this profile would use now for *provider_id* is the default profile's, read through the
    root fallback. Looks only: ``load_pool`` could save a copy of the default profile's key here, and Z.AI's
    endpoint is taken from the cache instead of being probed with the key."""
    from agent.credential_pool import PooledCredential, _profile_owns_pool_provider, hydrate_pool_rows
    from agent.credential_pool_selection import eligible_pool_entries
    from hermes_cli.auth import _global_auth_file_path, read_credential_pool

    if _global_auth_file_path() is None or _profile_owns_pool_provider(provider_id):
        return False
    entries = [PooledCredential.from_dict(provider_id, row)
               for row in read_credential_pool(provider_id) if isinstance(row, dict)]
    read = {entry.id: entry.access_token for entry in entries}
    hydrate_pool_rows(provider_id, entries, set(read), offline=True)
    if not entries:
        return login_inherited_from_root(provider_id)
    entries.sort(key=lambda entry: entry.priority)
    return (eligible_pool_entries(entries) or entries)[0].id in lent_row_ids(provider_id, entries, read)


def inherits_health_login(provider_id: str) -> bool:
    """Whether the login the bound profile uses for *provider_id* is the default profile's.

    Anthropic additionally requires the profile to actually read root's login: a profile with its
    own ``.anthropic_oauth.json`` or ``ANTHROPIC_TOKEN`` in its ``.env`` keeps its own health even
    while root also holds an Anthropic login.
    """
    from hermes_constants import get_hermes_home

    slug = (provider_id or "").strip().lower()
    if slug == "anthropic" and (get_hermes_home() / ".anthropic_oauth.json").is_file():
        return False
    return login_inherited_from_root(slug) and (slug != "anthropic" or reads_default_profile_login(slug))
