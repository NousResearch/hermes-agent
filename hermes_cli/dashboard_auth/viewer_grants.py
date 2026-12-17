"""Per-device sign-in grants on this listener: who is viewing, and revoking one device alone.

Every sign-in this listener completes for one device (a native app's RFC 8252 sign-in at
``/auth/native/token``, or a browser's cookie login) becomes a *grant*: an opaque id, the device's
own label (``X-Hermes-Device-Name``, else its User-Agent), the signed-in account and provider, its
scope, and when and from where it last made contact. A refresh rotates the grant's tokens and keeps
the grant; a refresh of a login no grant holds (made before grants were kept) enrolls it. Signing
out (``/auth/logout``) ends the device's grant as :func:`retire`.

Such a login's tokens from before its enrolling refresh (the access token it still holds, a socket
it opened with it) join the grant only through the provider's own name for the login
(``DashboardAuthProvider.session_key``, read from a token the provider signed): that old access
token is then refused with the grant, and a socket it opened beforehand is adopted and closed by a
revoke. Nothing the device presents pairs them otherwise. A provider that names no login (OIDC/Portal
JWT providers today) leaves them unlinkable: the old access token works until its own expiry and
such a socket stays open after the revoke until it ends; only the enrolled refresh lineage is refused.

:func:`revoke` ends one grant without touching the others: every token it ever held is refused from
then on (bearer, cookie, socket ``?token=``, socket tickets it minted, ``/auth/native/refresh``) and
every socket it opened is closed with ``web_session_sockets.SIGNED_OUT_CODE``. Sockets of other
grants, the agent runs they watch and the machine's connection registry are untouched.

The inventory and its revocations survive a restart: they are kept in ``STORE_PATH`` under the
listener's home (the gateway home on its Webapp, ``app.state.webapp_home``; else the Hermes home),
written atomically with mode 0600. The file holds no token: only SHA-256 digests of the tokens a
grant held, each with the time it stops opening anything, and, for a provider that names the login a
token belongs to (``DashboardAuthProvider.session_key``: the password provider's session id), a digest
of that name, so a revoked login stays refused under any spelling or rotation of its tokens even when
the provider keeps no record of its own. A revoked grant is kept until its last token expires (never
sooner than ``_REVOKED_RETENTION``). The refresh token stays in this process's memory only, so a
revoke in the process that issued the grant also asks the provider to end it (``revoke_session``);
after a restart the stored refusal alone holds.

Several processes share one home (a dashboard beside the gateway): every change re-reads the file,
applies itself and writes it back under one OS file lock (``<store>.lock``), so no process's grant or
revocation is lost to another's write, and every check re-reads the file when it changed. Persistence
fails closed: a change that cannot be saved raises :class:`PersistenceError` (a revoke is then not
reported done; a sign-in or refresh hands out nothing), and a store that cannot be read refuses every
grant token instead of guessing which were revoked.
While a process holds live sockets under any grant, one daemon thread re-checks the file every
``_REVOKE_POLL_INTERVAL`` seconds, so a revoke written elsewhere closes them with no request here;
the thread exits once no live socket is left and keeps no reference to a closed event loop.

A credential every device shares (the deployment session token, the loopback browser credential)
is never a grant: revoking it would sign every device out, so :func:`provider_capabilities` says so
and the only remedy stays rotating it (``hermes webapp --sign-out``).

A browser login behind the gateway Webapp's sign-in gate is bound to the browser credential
(``hermes_cli.webapp_sign_in``); its grant records that credential's generation (``bound_to``).
Replacing the credential ends those logins, so :func:`end_replaced` ends every grant bound to another
generation: at the rotation in the serving process (``browser_credential.on_rotate``) and wherever
the stored credential is read or replaced (``gateway.webapp_listener.browser_session_token``: the CLI
with no gateway running, a listener's start). Native apps and the standalone dashboard bind no
login to it, and keep theirs.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import secrets
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from hermes_cli import browser_credential

_log = logging.getLogger(__name__)

DEVICE_HEADER = "x-hermes-device-name"
#: Ticket ``extra`` key carrying the grant a socket ticket was minted under.
TICKET_KEY = "viewer_grant"
#: Where a listener's home keeps its grants (digests only, mode 0600).
STORE_PATH = Path("dashboard_auth") / "viewer-grants.json"
_MAX_LABEL = 80
#: Bound on remembered live grants (revoked ones are kept so their tokens stay refused).
_MAX_GRANTS = 512
#: How long a token stays linked to a live grant, and a live grant without contact is kept: the
#: longest the bundled providers' refresh tokens last (``webapp_sign_in.REFRESH_TOKEN_LIFETIME``).
_TOKEN_LIFETIME = 30 * 24 * 60 * 60
#: The least time a revoked grant stays refused; longer while any of its tokens is still valid.
_REVOKED_RETENTION = 3 * _TOKEN_LIFETIME
#: How long a change waits for another process holding the store's file lock.
_LOCK_TIMEOUT = 10.0
_STORE_VERSION = 2
#: Last-contact updates reach the file at most this often per grant.
_CONTACT_WRITE_INTERVAL = 60
#: While this process holds a live socket under a grant, how often the file is checked for a
#: revocation another process wrote, so that socket closes without waiting for a request here.
_REVOKE_POLL_INTERVAL = 2.0
#: Shared credentials: one secret every device holds, so no single device can be revoked.
_SHARED_PROVIDERS = {
    "session-token": "Every device signs in with the same deployment session token, so one device "
                     "cannot be revoked alone. Rotate the token to sign every device out.",
}
_STORED_FIELDS = ("id", "device", "kind", "provider", "user", "created_at", "last_contact", "last_ip",
                  "revoked_at")


@dataclass
class _Grant:
    id: str
    device: str
    kind: str  # "native-app" | "browser"
    provider: str
    user: str
    created_at: int
    last_contact: int
    last_ip: str
    revoked_at: int = 0
    bound_to: str = ""  # browser credential generation a Webapp login is bound to; "" when none
    refresh_token: str = ""  # this process's memory only; never written
    digests: dict[str, int] = field(default_factory=dict)  # token digest -> when it stops opening anything
    session_keys: set[str] = field(default_factory=set)  # digests of the provider's login name
    sockets: dict[int, tuple[Any, Any]] = field(default_factory=dict)  # id -> (weakref, loop)
    saved_contact: int = 0
    saved_revoked_at: int = 0  # local refusal protects access; only a committed revoke hides Retry


@dataclass
class _Store:
    path: Optional[Path]
    grants: dict[str, _Grant] = field(default_factory=dict)
    by_digest: dict[str, str] = field(default_factory=dict)
    by_key: dict[str, str] = field(default_factory=dict)
    #: Live sockets of a login no grant held when they opened, by its ``session_key`` digest.
    waiting: dict[str, dict[int, tuple[Any, Any]]] = field(default_factory=dict)
    stamp: Optional[tuple] = None  # ``utils.files.file_cache_version`` of the file as last read or written


class PersistenceError(RuntimeError):
    """The signed-in device list could not be read or saved; the change was not made durable."""


#: Prefix of a reference to a login no grant holds yet (:func:`grant_of`); grant ids never hold ":".
_LOGIN_REF = "login:"

_lock = threading.RLock()
_file_holder = threading.local()  # reentrancy of the store's OS file lock (``hermes_cli.auth._file_lock``)
_stores: dict[Optional[Path], _Store] = {}


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---- the store ----------------------------------------------------------------------------------

def _home_of(conn) -> Optional[Path]:
    """The home whose grants *conn* (a request or socket on the listener, its app, or the home
    itself) uses."""
    if isinstance(conn, Path):
        return conn
    scope = getattr(conn, "scope", None)
    app = scope.get("app") if isinstance(scope, dict) else conn
    home = getattr(getattr(app, "state", None), "webapp_home", None)
    if home is not None:
        return Path(home)
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:  # health: allow BLE001 -- no home resolvable: grants live in memory only
        return None


def _store_locked(conn) -> _Store:
    """*conn*'s store, merged with the file when it changed. Raises :class:`PersistenceError`."""
    home = _home_of(conn)
    store = _stores.get(home)
    if store is None:
        store = _stores[home] = _Store(path=None if home is None else home / STORE_PATH)
    if store.path is not None and _file_version(store.path) != store.stamp:
        with _file_locked(store):
            _sync_locked(store)
    return store


@contextlib.contextmanager
def _changing(conn):
    """Hold the store of *conn* for one change: this process's lock and the OS file lock, the file
    re-read first, and written back when the block completes. Raises :class:`PersistenceError` when
    the store cannot be read, locked or written; the file is then left as it was."""
    with _lock:
        home = _home_of(conn)
        store = _stores.get(home)
        if store is None:
            store = _stores[home] = _Store(path=None if home is None else home / STORE_PATH)
        with _file_locked(store):
            _sync_locked(store)
            yield store
            _write_locked(store)
            for grant in store.grants.values():
                grant.saved_revoked_at = grant.revoked_at


@contextlib.contextmanager
def _file_locked(store: _Store):
    if store.path is None:
        yield
        return
    from hermes_cli.auth import _file_lock

    lock_path = store.path.with_name(store.path.name + ".lock")
    try:
        with _file_lock(lock_path, _file_holder, _LOCK_TIMEOUT,
                        f"Timed out waiting for the signed-in device list lock ({lock_path})"):
            yield
    except (OSError, TimeoutError) as exc:
        raise PersistenceError(f"The signed-in device list is unavailable: {exc}") from exc


def _file_version(path: Path) -> Optional[tuple]:
    """Change key of the file (``None`` when there is none). Raises :class:`PersistenceError`."""
    from utils.files import file_cache_version

    try:
        return file_cache_version(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise PersistenceError(f"Could not read the signed-in device list: {exc}") from exc


def _sync_locked(store: _Store) -> None:
    """Merge the file into *store* (OS lock held). An unreadable or malformed file raises
    :class:`PersistenceError`: guessing would forget another process's revocations, and writing
    over it would erase them."""
    path = store.path
    if path is None:
        return
    stamp = _file_version(path)
    if stamp is not None and stamp == store.stamp:
        return
    if stamp is None:
        raw: Any = {}
    else:
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            raw = {}
        except (OSError, ValueError) as exc:
            raise PersistenceError(f"Could not read the signed-in device list {path}: {exc}") from exc
    rows = raw.get("grants", []) if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        raise PersistenceError(f"The signed-in device list {path} is not a grant list")
    legacy = raw.get("version", 1) == 1  # digests held when each token was linked
    # Validate the whole file before touching live grants. A malformed row must neither
    # poison the in-memory cache nor be discarded by the next successful write.
    if not all(_valid_grant_row(row) for row in rows):
        raise PersistenceError("The signed-in device list contains an invalid device record")
    for row in rows:
        _merge_locked(store, row, legacy=legacy)
    store.stamp = stamp


def _valid_grant_row(row: Any) -> bool:
    if not isinstance(row, dict) or not row.get("id"):
        return False
    for key in _STORED_FIELDS:
        value = row.get(key)
        if key in ("created_at", "last_contact", "revoked_at"):
            if type(value) is not int or value < 0:
                return False
        elif not isinstance(value, str):
            return False
    digests = row.get("digests", {})
    keys = row.get("session_keys", [])
    return (isinstance(digests, dict) and all(type(t) is int for t in digests.values())
            and isinstance(keys, list) and all(isinstance(k, str) for k in keys)
            and isinstance(row.get("bound_to", ""), str))


def _merge_locked(store: _Store, row: dict, *, legacy: bool = False) -> None:
    grant = store.grants.get(row["id"])
    if grant is None:
        grant = _Grant(**{k: row[k] for k in _STORED_FIELDS})
        grant.saved_contact = grant.last_contact
        store.grants[grant.id] = grant
    else:
        grant.revoked_at = grant.revoked_at or int(row.get("revoked_at") or 0)
        grant.last_contact = max(grant.last_contact, int(row.get("last_contact") or 0))
    grant.bound_to = grant.bound_to or str(row.get("bound_to") or "")
    grant.saved_revoked_at = int(row.get("revoked_at") or 0)
    for d, until in (row.get("digests") or {}).items():
        if isinstance(until, int):
            until += _TOKEN_LIFETIME if legacy else 0
            grant.digests[d] = max(grant.digests.get(d, 0), until)
            store.by_digest[d] = grant.id
    for k in row.get("session_keys") or []:
        if isinstance(k, str):
            grant.session_keys.add(k)
            store.by_key[k] = grant.id
            _adopt_locked(store, grant, k)
    if grant.revoked_at:  # revoked by another process: drop what this one still held
        grant.refresh_token = ""
        for ws, loop in _end_live_locked(grant):
            _close_on(ws, loop)


def _row(grant: _Grant) -> dict:
    row = {k: getattr(grant, k) for k in _STORED_FIELDS}
    row["bound_to"] = grant.bound_to
    row["digests"] = dict(grant.digests)
    row["session_keys"] = sorted(grant.session_keys)
    return row


def _write_locked(store: _Store) -> None:
    """Write *store* (OS lock held, file merged in). Raises :class:`PersistenceError`."""
    _prune_locked(store)
    if store.path is None:
        return
    from utils import atomic_json_write

    rows = [_row(g) for g in store.grants.values()]
    try:
        store.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_json_write(store.path, {"version": _STORE_VERSION, "grants": rows}, indent=None, mode=0o600)
    except OSError as exc:
        raise PersistenceError(f"Could not save the signed-in device list: {exc}") from exc
    store.stamp = _file_version(store.path)
    for grant in store.grants.values():
        grant.saved_contact = grant.last_contact


def _prune_locked(store: _Store) -> None:
    now = int(time.time())
    for grant in list(store.grants.values()):
        valid_until = max(grant.digests.values(), default=0)
        if grant.revoked_at:  # kept, every token with it, while any of them could still open something
            if max(grant.revoked_at + _REVOKED_RETENTION, valid_until) <= now:
                _forget_locked(store, grant)
        elif max(grant.last_contact + _TOKEN_LIFETIME, valid_until) <= now:
            _forget_locked(store, grant)
        else:  # tokens past their lifetime no longer open anything
            for d in [d for d, until in grant.digests.items() if until <= now]:
                del grant.digests[d]
                store.by_digest.pop(d, None)


class DeviceListFull(PersistenceError):
    """Every live login must remain individually revocable."""


def _admit_locked(store: _Store, grant: _Grant) -> None:
    # Under the same cross-process lock as the write. Existing devices can still
    # refresh at capacity; only a new login or first-time enrollment needs a slot.
    _prune_locked(store)
    if sum(not g.revoked_at for g in store.grants.values()) >= _MAX_GRANTS:
        raise DeviceListFull("The device list is full. Sign out a device on the host before signing in again.")
    store.grants[grant.id] = grant


def _forget_locked(store: _Store, grant: _Grant) -> None:
    store.grants.pop(grant.id, None)
    for d in grant.digests:
        store.by_digest.pop(d, None)
    for k in grant.session_keys:
        store.by_key.pop(k, None)


# ---- lookups ------------------------------------------------------------------------------------

def _label(request) -> str:
    headers = getattr(request, "headers", None) or {}
    raw = (headers.get(DEVICE_HEADER) or headers.get("user-agent") or "").strip()
    cleaned = "".join(ch for ch in raw if ch.isprintable())[:_MAX_LABEL]
    return cleaned or "Unknown device"


def _ip(request) -> str:
    client = getattr(request, "client", None)
    return getattr(client, "host", "") or ""


def _session_key(provider_name: str, provider, token: str) -> str:
    """Digest of the login *token* belongs to as *provider* names it, or ``""``."""
    hook = getattr(provider, "session_key", None)
    if not token or not callable(hook):
        return ""
    try:
        key = hook(token=token)
    except Exception:  # health: allow BLE001 -- a hook that raises names no login
        return ""
    return hashlib.sha256(f"{provider_name}\0{key}".encode()).hexdigest() if key else ""


def _login_keys(token: str) -> list[str]:
    """Digests of the provider logins *token* names, one per provider that names one."""
    from hermes_cli.dashboard_auth.registry import list_provider_entries

    return [k for e in list_provider_entries() if (k := _session_key(e.name, e.provider, token))]


def _keyed_grant_locked(store: _Store, token: str) -> Optional[_Grant]:
    """The grant whose provider login *token* names (any spelling or rotation of its tokens)."""
    if not store.by_key:
        return None
    for k in _login_keys(token):
        if gid := store.by_key.get(k):
            return store.grants.get(gid)
    return None


def _resolve_locked(store: _Store, ref: str) -> Optional[_Grant]:
    """The grant *ref* (a grant id, or a login reference from :func:`grant_of`) names now."""
    if ref.startswith(_LOGIN_REF):
        return store.grants.get(store.by_key.get(ref[len(_LOGIN_REF):], ""))
    return store.grants.get(ref)


def _adopt_locked(store: _Store, grant: _Grant, key: str) -> None:
    """Sockets opened by login *key* before any grant held it join *grant*, which now names that
    login; a revoked grant closes them at once."""
    for sock_id, (ref, loop) in store.waiting.pop(key, {}).items():
        if (ws := ref()) is None:
            continue
        if grant.revoked_at:
            _close_on(ws, loop)
        else:
            grant.sockets[sock_id] = (ref, loop)


def _grant_locked(store: _Store, token: str) -> Optional[_Grant]:
    grant = store.grants.get(store.by_digest.get(_digest(token), ""))
    return grant if grant is not None else _keyed_grant_locked(store, token)


def _link_locked(store: _Store, grant: _Grant, session) -> None:
    from hermes_cli.dashboard_auth import get_provider

    provider = get_provider(grant.provider)
    now = int(time.time())
    # A token opens things until its own expiry when the session names one (a password provider's
    # access token may outlive any refresh token), else for the longest refresh-token lifetime.
    # Linking a token again (an IdP handing back the same refresh token) extends it from now.
    access_until = max(now + _TOKEN_LIFETIME, int(getattr(session, "expires_at", 0) or 0))
    for token, until in ((session.access_token, access_until), (session.refresh_token, now + _TOKEN_LIFETIME)):
        if token:
            d = _digest(token)
            grant.digests[d] = max(grant.digests.get(d, 0), until)
            store.by_digest[d] = grant.id
            if k := _session_key(grant.provider, provider, token):
                grant.session_keys.add(k)
                store.by_key[k] = grant.id
                _adopt_locked(store, grant, k)


# ---- the listener's calls -----------------------------------------------------------------------

def _new_grant(request, session, kind: str, bound_to: Optional[str] = None) -> Optional[_Grant]:
    """A grant for *session*, or None for a shared credential (never one device's) or no token."""
    provider = getattr(session, "provider", "") or ""
    if provider in _SHARED_PROVIDERS or not (session.access_token or session.refresh_token):
        return None
    now = int(time.time())
    return _Grant(
        id=secrets.token_urlsafe(9), device=_label(request), kind=kind, provider=provider,
        user=session.email or session.display_name or session.user_id, created_at=now,
        last_contact=now, last_ip=_ip(request), refresh_token=session.refresh_token or "",
        bound_to=bound_to or "")


def issue(request, session, *, kind: str, bound_to: Optional[str] = None) -> Optional[str]:
    """Record a sign-in this listener just completed for one device; returns its grant id. Shared
    credentials are never recorded. *bound_to* is the browser credential generation a Webapp login
    was bound to (``webapp_sign_in.bind``), so replacing that credential ends the grant."""
    grant = _new_grant(request, session, kind, bound_to)
    if grant is None:
        return None
    with _lock:
        try:
            with _changing(request) as store:
                _admit_locked(store, grant)
                _link_locked(store, grant, session)
        except PersistenceError:
            if (store := _stores.get(_home_of(request))) is not None:
                _forget_locked(store, grant)
            raise
    return grant.id


def rotate(request, old_refresh_token: str, session, *, kind: str = "browser",
           bound_to: Optional[str] = None) -> bool:
    """A refresh rotated *old_refresh_token* into *session*: the grant keeps its id and gains the
    new tokens (the old ones stay linked, so a revoke refuses them as well). False when the grant
    was revoked while the refresh was in flight: the new tokens are linked to it all the same, so
    they are refused, the provider is asked to end the new refresh token, and the caller must not
    hand them out.

    A refresh token no grant holds belongs to a login made before this listener kept grants (or
    whose grant aged out while the provider still honoured it): the provider just accepted it, so
    the device is enrolled now as a *kind* grant, and from here on it is listed and revocable like
    one signed in today (bound to *bound_to*, as :func:`issue`). Concurrent refreshes of one token
    (coalesced to one rotation) enroll it once."""
    if not old_refresh_token:
        return True
    with _changing(request) as store:
        grant = (_grant_locked(store, old_refresh_token)
                 or store.grants.get(store.by_digest.get(_digest(session.access_token or ""), "")))
        if grant is None:
            grant = _new_grant(request, session, kind, bound_to)
            if grant is None:
                return True
            _admit_locked(store, grant)
            grant.digests[_digest(old_refresh_token)] = grant.created_at + _TOKEN_LIFETIME
            store.by_digest[_digest(old_refresh_token)] = grant.id
        _link_locked(store, grant, session)
        revoked = bool(grant.revoked_at)
        if not revoked:
            grant.refresh_token = session.refresh_token or grant.refresh_token
            grant.last_contact = int(time.time())
    if revoked and session.refresh_token:
        _revoke_at_provider(grant.provider, session.refresh_token)
    return not revoked


def grant_of(conn, token: Optional[str]) -> Optional[str]:
    """The grant id verified *token* belongs to on *conn*'s listener, or None. A revoked grant's id
    is answered too: a revoke landing after the caller's credential check still binds what it admits
    (a ticket ``grant_refused`` then refuses, a socket ``track_socket`` closes at once).

    A token no grant holds yet whose provider names its login (``session_key``) answers a reference
    to that login instead, which ``grant_refused`` and ``track_socket`` resolve when used: the
    login's enrolling refresh (:func:`rotate`) then adopts a socket it opened, so revoking the grant
    closes it. Raises :class:`PersistenceError` when the store cannot be read."""
    if not token:
        return None
    with _lock:
        grant = _grant_locked(_store_locked(conn), token)
        if grant is not None:
            return grant.id
    keys = _login_keys(token)
    return _LOGIN_REF + keys[0] if keys else None


def refused(conn, *tokens: Optional[str]) -> bool:
    """Whether any of *tokens* belongs to a revoked grant on *conn*'s listener, by its digest or by
    the provider login it names. True when the store cannot be read (fail closed)."""
    if not any(tokens):
        return False
    with _lock:
        try:
            store = _store_locked(conn)
        except PersistenceError as exc:
            _log.error("Refusing device tokens: %s", exc)
            return True
        for token in tokens:
            if token:
                grant = _grant_locked(store, token)
                if grant is not None and grant.revoked_at:
                    return True
    return False


def grant_refused(conn, grant_id: Optional[str]) -> bool:
    """Whether grant *grant_id* (as carried by a socket ticket) was revoked. True when the store
    cannot be read (fail closed)."""
    if not grant_id:
        return False
    with _lock:
        try:
            grant = _resolve_locked(_store_locked(conn), grant_id)
        except PersistenceError as exc:
            _log.error("Refusing a device socket ticket: %s", exc)
            return True
        return grant is not None and bool(grant.revoked_at)


def touch(request, token: str) -> None:
    """Record contact by the grant *token* belongs to (written at most once a minute per grant).
    Contact is bookkeeping, not a refusal: a store that cannot be saved only logs."""
    if not token:
        return
    with _lock:
        try:
            store = _store_locked(request)
            grant = store.grants.get(store.by_digest.get(_digest(token), ""))
            if grant is None or grant.revoked_at:
                return
            grant.last_contact = int(time.time())
            if ip := _ip(request):
                grant.last_ip = ip
            if grant.last_contact - grant.saved_contact >= _CONTACT_WRITE_INTERVAL:
                with _changing(request):
                    pass
        except PersistenceError as exc:
            _log.warning("Could not record device contact: %s", exc)


def track_socket(ws, grant_id: Optional[str]) -> None:
    """Keep live socket *ws*, opened under *grant_id* (or a login reference, :func:`grant_of`), so
    revoking that grant closes it; a login no grant holds yet keeps it until one enrolls it."""
    if not grant_id:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    with _lock:
        try:
            store = _store_locked(ws)
            grant = _resolve_locked(store, grant_id)
        except PersistenceError as exc:  # whether this device was revoked is unknown: close it
            _log.error("Closing a device socket: %s", exc)
            _close_on(ws, loop)
            return
        if grant is None:
            if grant_id.startswith(_LOGIN_REF):
                store.waiting.setdefault(grant_id[len(_LOGIN_REF):], {})[id(ws)] = (weakref.ref(ws), loop)
                if store.path is not None:
                    _watch_locked()
            return
        _live_sockets_locked(grant)
        grant.sockets[id(ws)] = (weakref.ref(ws), loop)
        grant.last_contact = int(time.time())
        revoked = bool(grant.revoked_at)
        if not revoked and store.path is not None:
            _watch_locked()
    if revoked:
        _close_on(ws, loop)


def _socket_ended(ws) -> bool:
    from starlette.websockets import WebSocketState

    if getattr(ws, "closed", False):  # web_session_sockets._TrackedPluginSocket
        return True
    return WebSocketState.DISCONNECTED in (getattr(ws, "application_state", None),
                                           getattr(ws, "client_state", None))


def _live_sockets_locked(grant: _Grant) -> int:
    """Drop *grant*'s sockets that are gone, ended, or whose event loop closed (so no closed loop
    stays referenced); returns how many remain."""
    return _prune_sockets(grant.sockets)


def _prune_sockets(sockets: dict[int, tuple[Any, Any]]) -> int:
    for key, (ref, loop) in list(sockets.items()):
        ws = ref()
        if ws is None or loop.is_closed() or _socket_ended(ws):
            del sockets[key]
    return len(sockets)


def _live_waiting_locked(store: _Store) -> int:
    """Live sockets of logins no grant holds yet, dropping the ended ones and empty logins."""
    for key in [k for k, socks in store.waiting.items() if not _prune_sockets(socks)]:
        del store.waiting[key]
    return sum(len(socks) for socks in store.waiting.values())


_poller: Optional[threading.Thread] = None


def _watch_locked() -> None:
    """Start the revocation poller unless it runs (a fork leaves a dead handle: start anew)."""
    global _poller
    if _poller is None or not _poller.is_alive():
        # One process-wide watcher reads explicit store paths, never a viewer’s request context.
        _poller = threading.Thread(target=_poll_revocations, name="viewer-grants-revocations", daemon=True)  # health: allow HX012 -- no request or profile retained
        _poller.start()


def _poll_revocations() -> None:
    """Re-read each store holding live sockets so a revoke another process wrote closes them
    (``_merge_locked``); exit once none is left. Clearing ``_poller`` under the lock it checks under
    means a socket tracked after the last pass starts a new thread."""
    global _poller
    while True:
        time.sleep(_REVOKE_POLL_INTERVAL)
        with _lock:
            watched = [s for s in _stores.values() if s.path is not None
                       and (sum(_live_sockets_locked(g) for g in s.grants.values() if not g.revoked_at)
                            + _live_waiting_locked(s))]
            if not watched:
                if _poller is threading.current_thread():
                    _poller = None
                return
            for store in watched:
                try:
                    with _file_locked(store):
                        _sync_locked(store)
                except PersistenceError as exc:
                    _log.error("Closing device sockets: %s", exc)
                    for grant in store.grants.values():
                        for ws, loop in _end_live_locked(grant):
                            _close_on(ws, loop)


async def _close(ws) -> None:
    from starlette.websockets import WebSocketDisconnect

    from hermes_cli.web_session_sockets import SIGNED_OUT_CODE
    with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):
        await ws.close(code=SIGNED_OUT_CODE, reason="Device access revoked")


def _close_on(ws, loop) -> bool:
    if loop.is_closed():
        return False
    coro = _close(ws)
    try:
        asyncio.run_coroutine_threadsafe(coro, loop)
    except RuntimeError:  # the loop closed after the check (poller thread): nothing left to close
        coro.close()
        return False
    return True


def _end_live_locked(grant: _Grant) -> list[tuple[Any, Any]]:
    live = [(ws, loop) for ref, loop in grant.sockets.values() if (ws := ref()) is not None]
    grant.sockets.clear()
    return live


def revoke(conn, grant_id: str) -> Optional[dict[str, Any]]:
    """Revoke one grant on *conn*'s listener: refuse its tokens (kept on disk, so a restart does not
    let them back), close its sockets, and ask its provider to end the refresh token when this
    process still holds it. None when no such grant exists. Idempotent.

    Raises :class:`PersistenceError` when the revocation cannot be saved: it is not done, since a
    restart or another process sharing the home would let the device back. This process still
    refuses the grant and closes its sockets meanwhile; retrying saves it."""
    live: list[tuple[Any, Any]] = []
    refresh_token = provider_name = ""
    failed: Optional[PersistenceError] = None
    with _lock:
        store = None
        try:
            with _changing(conn) as store:
                grant = store.grants.get(grant_id)
                if grant is None:
                    return None
                grant.revoked_at = grant.revoked_at or int(time.time())
                live = _end_live_locked(grant)
                refresh_token, grant.refresh_token = grant.refresh_token, ""
                provider_name = grant.provider
        except PersistenceError as exc:
            # Not saved, so not done; this process still refuses all it can until a retry saves it.
            failed = exc
            grant = store.grants.get(grant_id) if store is not None else None
            if grant is not None:
                grant.revoked_at = grant.revoked_at or int(time.time())
                live += _end_live_locked(grant)
                refresh_token = refresh_token or grant.refresh_token
                provider_name, grant.refresh_token = grant.provider, ""
    closed = sum(_close_on(ws, loop) for ws, loop in live)
    if failed is not None:
        if refresh_token:
            _revoke_at_provider(provider_name, refresh_token)
        raise failed
    if refresh_token:
        _revoke_at_provider(provider_name, refresh_token)
    _log.info("Revoked device grant %s; closing %d sockets", grant_id, closed)
    return {"id": grant_id, "closed_sockets": closed}


def retire(conn, *tokens: Optional[str]) -> Optional[str]:
    """The device holding *tokens* signed itself out (``/auth/logout``): end its grant as a revoke
    does (its tokens refused from then on, here and after a restart, and its sockets closed), so
    the list shows it signed out rather than still signed in. The caller has already asked the
    providers to end the login, so none is asked again. Returns the grant id, or None when no grant
    holds any of *tokens* (a shared credential, a login made before grants were kept)."""
    from hermes_cli.dashboard_auth.refresh_singleflight import forget as forget_refresh

    live: list[tuple[Any, Any]] = []
    try:
        with _changing(conn) as store:
            grant = next((g for t in tokens if t and (g := _grant_locked(store, t)) is not None), None)
            if grant is None:
                return None
            grant.revoked_at = grant.revoked_at or int(time.time())
            grant.refresh_token = ""
            live = _end_live_locked(grant)
    finally:
        for token in tokens:
            if token:
                forget_refresh(token)
        for ws, loop in live:
            _close_on(ws, loop)
    return grant.id


def end_replaced(home: Path, generation: str) -> int:
    """The browser credential of *home*'s Webapp is now the one of *generation*: end every grant
    bound to another (as :func:`retire`: listed as signed out, its tokens refused here and after a
    restart, its sockets closed). Grants bound to none (native apps, the standalone dashboard) are
    untouched. Returns how many ended; writes nothing when none did. Raises
    :class:`PersistenceError` when the list cannot be read or saved."""
    from hermes_cli.dashboard_auth.refresh_singleflight import forget as forget_refresh

    def replaced(store: _Store) -> list[_Grant]:
        return [g for g in store.grants.values() if g.bound_to and g.bound_to != generation and not g.revoked_at]

    live: list[tuple[Any, Any]] = []
    refresh_tokens: list[str] = []
    with _lock:
        if not replaced(_store_locked(home)):
            return 0
        with _changing(home) as store:
            ended = replaced(store)
            for grant in ended:
                grant.revoked_at = int(time.time())
                refresh_tokens.append(grant.refresh_token)
                grant.refresh_token = ""
                live += _end_live_locked(grant)
    for token in filter(None, refresh_tokens):
        forget_refresh(token)  # a cached rotation of an ended login must not be replayed
    for ws, loop in live:
        _close_on(ws, loop)
    _log.info("Browser credential replaced: signed out %d browser device(s)", len(ended))
    return len(ended)


def _end_replaced_here() -> int:
    """Revoker for ``browser_credential.rotate``: end the grants bound to the credential this
    process just replaced, in every home it holds grants for. Never raises: the rotation has
    happened, and the binding refuses those logins whatever the list says."""
    generation = browser_credential.generation()
    ended = 0
    for home in [h for h in list(_stores) if h is not None]:
        try:
            ended += end_replaced(home, generation)
        except PersistenceError as exc:
            _log.error("Could not mark replaced browser logins signed out: %s", exc)
    return ended


browser_credential.on_rotate("device grants", _end_replaced_here)


def _revoke_at_provider(name: str, refresh_token: str) -> None:
    from hermes_cli.dashboard_auth import get_provider
    from hermes_cli.dashboard_auth.refresh_singleflight import forget as forget_refresh

    forget_refresh(refresh_token)  # a cached rotation of this grant must not be replayed
    provider = get_provider(name)
    if provider is None:
        return
    try:
        provider.revoke_session(refresh_token=refresh_token)
    except Exception:  # health: allow BLE001 -- best-effort by contract; the local refusal holds
        _log.warning("Provider %s failed to revoke a device grant", name, exc_info=True)


def inventory(conn) -> list[dict[str, Any]]:
    """Every recorded grant on *conn*'s listener, newest contact first; never a token."""
    with _lock:
        rows = []
        for g in _store_locked(conn).grants.values():
            open_sockets = sum(1 for ref, _l in g.sockets.values() if ref() is not None)
            rows.append({
                "id": g.id, "device": g.device, "kind": g.kind, "provider": g.provider,
                "user": g.user, "scope": "full access as the signed-in account",
                "created_at": g.created_at, "last_contact": g.last_contact, "last_ip": g.last_ip,
                "open_sockets": open_sockets, "revoked": bool(g.saved_revoked_at),
                "revoked_at": g.saved_revoked_at or None})
    return sorted(rows, key=lambda r: r["last_contact"], reverse=True)


def provider_capabilities() -> list[dict[str, Any]]:
    """Per auth provider a device signs in with: whether one device can be revoked alone.

    ``credential`` says why: ``"device"`` (each sign-in is its own grant, revocable alone) or
    ``"shared"`` (one secret every device holds; only rotating it signs anyone out). A machine
    credential (``supports_session`` False, e.g. drain) signs no device in, so per-device
    revocation means nothing for it and it is not listed: it is neither revocable nor a shared
    device credential."""
    from hermes_cli.dashboard_auth.registry import list_session_entries

    out = []
    for entry in list_session_entries():
        shared = _SHARED_PROVIDERS.get(entry.name, "")
        out.append({"provider": entry.name, "credential": "shared" if shared else "device",
                    "individual_revocation": not shared, "reason": shared})
    return out


def _reset_for_tests() -> None:
    """Forget every loaded store, as a new process starts with only the files."""
    with _lock:
        _stores.clear()
