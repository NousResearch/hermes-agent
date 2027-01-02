"""Behind the sign-in gate, a Webapp login lasts only while the browser credential it is bound to does.

On the gateway's Webapp (``app.state.ui_surface == "webapp"``) with the sign-in gate engaged, every
successful cookie login (a password login or an OAuth callback) also sets the cookie
``hermes_webapp_signin_<gateway>``: the hex HMAC-SHA256 of ``"webapp-sign-in"`` keyed with the browser
session token the gateway serves (``web_server._SESSION_TOKEN``, kept in the gateway home by ``gateway.webapp_listener``). The gate treats
a cookie session without a matching value as signed out. Replacing that token (``hermes webapp
--sign-out``, or the CLI replacing the stored token while no gateway runs) therefore signs every browser
out, whichever provider it signed in with. ``<gateway>`` comes from a digest of the gateway's home
(:func:`cookie_gateway`), and the Webapp's listener names every sign-in cookie it sets that way, so two
gateways' Webapps on one hostname keep their own logins and leave the standalone dashboard's alone.

A request that passes records the generation of the credential it was checked against
(``hermes_cli.browser_credential``) on ``request.state.webapp_sign_in``; the socket tickets it mints
carry that generation, so the sockets they open are tracked (``web_session_sockets.track``) and close
at sign-out, and a ticket minted before a sign-out opens nothing after it. The standalone dashboard
never sets or checks the binding.

Such a login's cookies also hold the sign-in provider's access and refresh token. Presented on their own
(``Authorization: Bearer``, a socket's ``?token=``, ``/auth/native/refresh``) they would skip the
binding, and a list of tokens to refuse cannot catch them: a provider may accept many spellings of one
token (the bundled password provider decodes base64 leniently, so the quoted cookie value verifies too).
So on the gateway's Webapp behind the gate a provider token works on its own only where no browser login
on it can hold the token. First, when this listener gave it to a native app's sign-in (RFC 8252: ``/auth/native/token``, then ``/auth/native/refresh``). The
listener keeps a digest of each such token until it expires, in ``RECORD_PATH`` under the gateway home
(``app.state.webapp_home``), so native apps stay signed in across a restart and a sign-out. A browser
login's tokens therefore work only as that login's cookies and end with it. The deployment session
token (``HERMES_DASHBOARD_SESSION_TOKEN``) also works as a bearer or ``?token=`` while the
session-token provider is registered (:func:`access_token_works_alone`): no browser login holds it,
and it has no refresh. So does an access token a registered provider says its IdP issued straight to a
native app, never through a browser login (``DashboardAuthProvider.issued_to_native_app``; the Nous
Portal's token exchange for Hermes Desktop and the mobile apps), as long as that same provider verifies
it (``dashboard_auth.middleware.verify_bearer``): no browser login on this listener holds it either, and
the refresh route still refuses it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import threading
import time
from pathlib import Path
from typing import NamedTuple, Optional

from fastapi import HTTPException, Request
from fastapi.responses import Response

from hermes_cli import browser_credential

_MESSAGE = b"webapp-sign-in"
_log = logging.getLogger(__name__)

#: Where the gateway home keeps the digests of the provider tokens its listener gave native apps.
RECORD_PATH = Path("webapp") / "native-sign-in-tokens.json"
#: How long a refresh token stays recorded. Providers do not say when theirs expire; this is the longest
#: the bundled providers issue (the password provider's 30 days) and how long a browser keeps one.
REFRESH_TOKEN_LIFETIME = 30 * 24 * 60 * 60


class _Record(NamedTuple):
    expires: int
    login: str | None = None  # Pre-upgrade logins stay unlinked through renewal.


_records_lock = threading.Lock()
#: Per gateway home: digest -> record. Read once per
#: process; this process is its only writer.
_records: dict[Optional[Path], dict[str, _Record]] = {}


def binding(token: str) -> str:
    """The ``hermes_webapp_signin`` value for browser session token *token*."""
    return hmac.new(token.encode(), _MESSAGE, hashlib.sha256).hexdigest()


def applies(request: Request) -> bool:
    """Whether *request* reaches the gateway's Webapp behind the sign-in gate."""
    state = request.app.state
    return getattr(state, "ui_surface", None) == "webapp" and bool(getattr(state, "auth_required", False))


def check(request: Request) -> bool:
    """Whether the cookie login on *request* is bound to the browser credential in use now. When it
    is, records that credential's generation on ``request.state.webapp_sign_in``."""
    from hermes_cli.dashboard_auth.cookies import read_webapp_signin_cookie

    token = browser_credential.current()
    presented = read_webapp_signin_cookie(request, _gateway(request)) or ""
    if not hmac.compare_digest(presented.encode(), binding(token).encode()):
        return False
    request.state.webapp_sign_in = browser_credential.generation_of(token)
    return True


def warn_lost_lan_address(request: Request) -> None:
    """Log why the Portal is about to refuse this Nous sign-in when this machine's LAN address changed
    since it was registered (``webapp_access.lost_lan_origin``). The sign-in goes on: only the Portal
    knows every address it accepts."""
    from hermes_cli import webapp_access
    from hermes_cli.dashboard_auth.prefix import resolve_public_url

    state = request.app.state
    home = getattr(state, "webapp_home", None)
    if home is not None:
        webapp_access.warn_lost_lan_address(Path(home), getattr(state, "bound_host", None) or "", resolve_public_url(state))


def sign_in_of(request: Request) -> Optional[str]:
    """The browser credential generation *request*'s login was checked against, or None off the
    Webapp's gate (the socket tickets it mints then carry no binding)."""
    return getattr(request.state, "webapp_sign_in", None)


def _set(response: Response, request: Request, token: str) -> None:
    from hermes_cli.dashboard_auth.cookies import detect_https, set_webapp_signin_cookie
    from hermes_cli.dashboard_auth.prefix import prefix_from_request

    set_webapp_signin_cookie(response, value=binding(token), use_https=detect_https(request),
                             prefix=prefix_from_request(request), gateway=_gateway(request))


def bind(response: Response, request: Request) -> None:
    """Bind the login *request* just completed to the browser credential in use now."""
    if applies(request):
        _set(response, request, browser_credential.current())


def renew(response: Response, request: Request) -> None:
    """Keep the binding as long-lived as the session cookies a refresh just rotated, unless the
    credential it was checked against was replaced while the request ran."""
    token = browser_credential.current_if(sign_in_of(request))
    if token is not None:
        _set(response, request, token)


def token_works_alone(request: Request, token: str) -> bool:
    """Whether provider token *token* may be used on its own (a bearer header, a socket's
    ``?token=``, the refresh route) on *request*'s listener: anywhere but the gateway's Webapp behind
    the gate, as on main; there, only when this listener gave it to a native app's sign-in and it has
    not expired."""
    if not applies(request):
        return True
    with _records_lock:
        records = _loaded(_home(request))
        record = records.get(_digest(token))
        if not record or record.expires <= time.time():
            return False
        if record.login:
            request.state.webapp_sign_in = record.login
        return True


def is_current(binding: str) -> bool:
    if not binding.startswith("native:"):
        return browser_credential.is_current(binding)
    with _records_lock:
        return any(r.login == binding for records in _records.values() for r in records.values())


def revoke_native(request: Request, login: str, token: str, access_token: str) -> tuple[str | None, bool]:
    home = _home(request)
    with _records_lock:
        records = _loaded(home)
        # Access can outlast refresh; either may identify the same login.
        matched = {
            record.login
            for candidate in (token, access_token)
            if candidate and (record := records.get(_digest(candidate))) and record.login
        }
        if login:
            target = login if login in matched else None
        else:
            # Fail closed if both tokens were sent and point to different logins.
            target = next(iter(matched)) if len(matched) == 1 else None
        if not target:
            return None, False
        for key in [k for k, r in records.items() if r.login == target]:
            del records[key]
        return target, home is None or _write(home / RECORD_PATH, records)


def access_token_works_alone(request: Request, token: str) -> bool:
    """Whether *token* may be used on its own as an access token (a bearer header, a socket's
    ``?token=``) by any provider that verifies it: as :func:`token_works_alone` (looked up at call
    time, so a patch of it applies), or when it is the deployment session token the registered
    session-token provider holds. The refresh route keeps :func:`token_works_alone`: the deployment
    session token has no refresh. A Portal machine pass is admitted by its own provider only
    (``dashboard_auth.middleware.verify_bearer``)."""
    return token_works_alone(request, token) or _is_deployment_token(token)


def _is_deployment_token(token: str) -> bool:
    """Whether *token* is the deployment session token the registered session-token provider read at
    startup. No browser login holds it: that provider has no sign-in."""
    from hermes_cli.dashboard_auth import get_provider

    matches = getattr(get_provider("session-token"), "matches_token", None) if token else None
    return callable(matches) and bool(matches(token))


def gave_native_app(
        request: Request, session, renewal: str = "", *, reads_body: bool = False) -> tuple[str | None, bool]:
    """Record that this listener just gave *session*'s tokens to a native app's sign-in, so they work
    on their own on the gateway's Webapp behind the gate (:func:`token_works_alone`). Returns the login
    and whether a client that reads its id from the body (*reads_body*) has ever held it."""
    if not applies(request):
        return None, False
    now = int(time.time())
    given = ((session.access_token, int(session.expires_at or 0) or now + REFRESH_TOKEN_LIFETIME),
             (session.refresh_token, now + REFRESH_TOKEN_LIFETIME))
    home = _home(request)
    with _records_lock:
        records = _loaded(home)
        previous = records.get(_digest(renewal)) if renewal else None
        if renewal and not previous:  # Signed out during provider I/O.
            raise HTTPException(401, "Native sign-in has ended")
        login = previous.login if previous else "native:" + secrets.token_hex(16)
        pairs = {_digest(token): _Record(expires, login) for token, expires in given if token}
        if any(key in records and records[key].login != login for key in pairs):
            raise HTTPException(409, "Provider returned a token already in use")
        # Noted as one more record of the login, under its id, which no token's digest can equal: v1.1.0
        # drops a record with a third field, but keeps this one through a rollback.
        if login and (reads_body or login in records):
            pairs[login] = _Record(max(r.expires for r in pairs.values()), login)
        records.update(pairs)
        for key in [key for key, record in records.items() if record.expires <= now]:
            del records[key]
        if home is not None:
            _write(home / RECORD_PATH, records)
        return login, login in pairs


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _home(request: Request) -> Optional[Path]:
    home = getattr(request.app.state, "webapp_home", None)
    return Path(home) if home is not None else None


def cookie_gateway(request: Request) -> str:
    """The suffix the gateway's Webapp gives every sign-in cookie it sets (``hermes_session_at_<it>``
    and the rest, ``hermes_cli.dashboard_auth.cookies``): cookies are not scoped to a port. ``""`` off
    the Webapp, where the standalone dashboard keeps main's names."""
    return _gateway(request) if getattr(request.app.state, "ui_surface", None) == "webapp" else ""


def _gateway(request: Request) -> str:
    """This gateway's name in its sign-in cookie: a digest of its home, the same across restarts and
    different for every gateway on one machine (each home has its own); ``""`` without a home."""
    home = _home(request)
    return "" if home is None else hashlib.sha256(str(home.absolute()).encode()).hexdigest()[:16]


def _loaded(home: Optional[Path]) -> dict[str, _Record]:
    """*home*'s record, read from its file on first use (call with ``_records_lock`` held). Without a
    home it lives in memory only."""
    if home in _records:
        return _records[home]
    stored: object = {}
    if home is not None:
        try:
            stored = json.loads((home / RECORD_PATH).read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:  # native apps sign in again
            _log.warning("Could not read the Webapp's record of native sign-ins: %s", exc)
    records: dict[str, _Record] = {}
    if isinstance(stored, dict):
        for key, value in stored.items():
            match value:
                case int(expires):
                    records[key] = _Record(expires)
                case [int(expires), login] if login is None or isinstance(login, str) and login.startswith("native:"):
                    records[key] = _Record(expires, login)
    _records[home] = records
    return records


def _write(path: Path, records: dict[str, _Record]) -> bool:
    from utils import atomic_write_text

    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(records, separators=(",", ":")) + "\n", mode=0o600)
        return True
    except OSError as exc:  # this process still accepts them; after a restart native apps sign in again
        _log.warning("Could not save the Webapp's record of native sign-ins: %s", exc)
        return False


def _reset_for_tests() -> None:
    """Forget every loaded record, as a new process starts with only the files."""
    with _records_lock:
        _records.clear()
