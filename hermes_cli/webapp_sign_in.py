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
So on the gateway's Webapp behind the gate a provider token works on its own only when this listener
gave it to a native app's sign-in (RFC 8252: ``/auth/native/token``, then ``/auth/native/refresh``). The
listener keeps a digest of each such token until it expires, in ``RECORD_PATH`` under the gateway home
(``app.state.webapp_home``), so native apps stay signed in across a restart and a sign-out. A browser
login's tokens therefore work only as that login's cookies and end with it. The deployment session
token (``HERMES_DASHBOARD_SESSION_TOKEN``) also works as a bearer or ``?token=`` while the
session-token provider is registered (:func:`access_token_works_alone`): no browser login holds it,
and it has no refresh. So does an agent token the Nous Portal minted for a native app's session by
token exchange (Hermes Desktop opening a Cloud agent): the portal hands it straight to the app, so no
browser login holds one either, and it has no refresh.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import Request
from fastapi.responses import Response

from hermes_cli import browser_credential

_MESSAGE = b"webapp-sign-in"
_log = logging.getLogger(__name__)

#: Where the gateway home keeps the digests of the provider tokens its listener gave native apps.
RECORD_PATH = Path("webapp") / "native-sign-in-tokens.json"
#: How long a refresh token stays recorded. Providers do not say when theirs expire; this is the longest
#: the bundled providers issue (the password provider's 30 days) and how long a browser keeps one.
REFRESH_TOKEN_LIFETIME = 30 * 24 * 60 * 60

_records_lock = threading.Lock()
#: Per gateway home: token digest -> expiry in Unix seconds. Read from the home's file once per
#: process; this process is its only writer.
_records: dict[Optional[Path], dict[str, int]] = {}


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
        expires = _loaded(_home(request)).get(_digest(token))
    return expires is not None and expires > time.time()


def access_token_works_alone(request: Request, token: str) -> bool:
    """Whether *token* may be used on its own as an access token (a bearer header, a socket's
    ``?token=``): as :func:`token_works_alone` (looked up at call time, so a patch of it applies), when
    it is the deployment session token the registered session-token provider holds, or when it reads
    as an agent token the Nous Portal minted for a native app's session
    (:func:`_is_portal_native_app_token`). The refresh route keeps :func:`token_works_alone`: neither
    of the last two has a refresh."""
    return (token_works_alone(request, token) or _is_deployment_token(token)
            or _is_portal_native_app_token(token))


#: The ``sid`` prefixes of the Nous Portal's native-app sessions (Hermes Desktop ``hdk_``, Hermes Mobile
#: ``hmb_``). The portal gives every agent token it derives from such a session by token exchange
#: (RFC 8693) that session's ``sid``; a browser login's tokens carry its agent sign-in's ``acg_`` sid,
#: and a device-flow login's ``sid_``.
_PORTAL_NATIVE_APP_SID_PREFIXES = ("hdk_", "hmb_")
#: The scope every agent dashboard token carries.
_AGENT_DASHBOARD_SCOPE = "agent_dashboard:access"
#: The portal's agent OAuth contract version that pins that ``sid`` naming (its "token exchange from a
#: native client" section: an exchanged token's ``sid`` is the native session's, ``hdk_``/``hmb_``).
#: The portal stamps ``oauth_contract_version`` on every token; a token on any other version, or
#: without the claim, keeps main's rule, so a contract bump closes this path until it is revisited.
_PORTAL_CONTRACT_VERSION = 1


def _is_portal_native_app_token(token: str) -> bool:
    """Whether *token* reads as an agent dashboard token the Nous Portal minted for a native app's
    session (a JWT on contract version ``_PORTAL_CONTRACT_VERSION`` whose ``sid`` has a native-app prefix
    and whose ``scope`` holds ``agent_dashboard:access``). The portal hands those straight to the app,
    so no browser login holds one and letting it work alone skips no binding. Read without verifying:
    this only lets the token reach the provider stack, which still checks its signature, issuer,
    audience and scope."""
    parts = token.split(".")
    if len(parts) != 3 or not parts[1]:
        return False
    try:
        claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
    except (ValueError, binascii.Error):
        return False
    if not isinstance(claims, dict):
        return False
    if claims.get("oauth_contract_version") != _PORTAL_CONTRACT_VERSION:
        return False
    sid, scope = claims.get("sid"), claims.get("scope")
    return (isinstance(sid, str) and sid.startswith(_PORTAL_NATIVE_APP_SID_PREFIXES)
            and isinstance(scope, str) and _AGENT_DASHBOARD_SCOPE in scope.split())


def _is_deployment_token(token: str) -> bool:
    """Whether *token* is the deployment session token the registered session-token provider read at
    startup. No browser login holds it: that provider has no sign-in."""
    from hermes_cli.dashboard_auth import get_provider

    matches = getattr(get_provider("session-token"), "matches_token", None) if token else None
    return callable(matches) and bool(matches(token))


def gave_native_app(request: Request, session) -> None:
    """Record that this listener just gave *session*'s tokens to a native app's sign-in, so they work
    on their own on the gateway's Webapp behind the gate (:func:`token_works_alone`)."""
    if not applies(request):
        return
    now = int(time.time())
    given = ((session.access_token, int(session.expires_at or 0) or now + REFRESH_TOKEN_LIFETIME),
             (session.refresh_token, now + REFRESH_TOKEN_LIFETIME))
    home = _home(request)
    with _records_lock:
        records = _loaded(home)
        for token, expires in given:
            if token:
                records[_digest(token)] = expires
        for key in [key for key, expires in records.items() if expires <= now]:
            del records[key]
        if home is not None:
            _write(home / RECORD_PATH, records)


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


def _loaded(home: Optional[Path]) -> dict[str, int]:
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
    records = ({key: value for key, value in stored.items() if isinstance(value, int)}
               if isinstance(stored, dict) else {})
    _records[home] = records
    return records


def _write(path: Path, records: dict[str, int]) -> None:
    from utils import atomic_write_text

    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(records, separators=(",", ":")) + "\n", mode=0o600)
    except OSError as exc:  # this process still accepts them; after a restart native apps sign in again
        _log.warning("Could not save the Webapp's record of native sign-ins: %s", exc)


def _reset_for_tests() -> None:
    """Forget every loaded record, as a new process starts with only the files."""
    with _records_lock:
        _records.clear()
