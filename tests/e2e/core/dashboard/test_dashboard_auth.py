"""Dashboard auth: every mounted ``/api/*`` route and every WebSocket route refuses a caller without
the session token (issue class: unauthenticated dashboard access, GHSA-ppp5-vxwm-4cf7 family).

A relationship test, not a list: the route inventory is read at runtime from the SAME app the live
server runs (``app.routes`` in a sandboxed interpreter, unioned with the live ``/openapi.json``), so a
route added tomorrow is covered the day it lands. The only exemptions are the ones the server itself
declares public (``PUBLIC_API_PATHS`` and the MCP OAuth redirect target, which a browser reaches from
the identity provider without our header). Because that allowlist comes from production, the
exemptions are held to their own contract instead of being trusted: a public route is either
GET-only or refuses an uncredentialed call by its own mechanism (``/api/cron/fire`` verifies a
NAS-minted JWT), and no public response carries the sandbox's secrets.

Every credential channel is probed per route: the ``X-Hermes-Session-Token`` header, the legacy
``Authorization: Bearer``, and the ``?token=`` query string. The query channel exists only for
download links (no header can ride on a URL the OS shell opens), so the REAL token in ``?token=``
must be refused everywhere else.

Controls keep each negative honest: the provisioned token (the dashboard's pages carry none) opens
every GET route and the chat WebSockets, and a cross-origin page holding the token is still
refused (CSWSH / DNS rebinding).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from . import _helpers as H

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX PTY dashboard")

_INVENTORY = r"""
import json
from fastapi.routing import APIRoute, APIWebSocketRoute
from hermes_cli.web_server import app
from hermes_cli.dashboard_auth.public_paths import PUBLIC_API_PATHS
http = sorted({(m, r.path) for r in app.routes if isinstance(r, APIRoute) for m in r.methods if m != "HEAD"})
ws = sorted({r.path for r in app.routes if isinstance(r, APIWebSocketRoute)})
print(json.dumps({"http": http, "ws": ws, "public": sorted(PUBLIC_API_PATHS)}))
"""
# The OAuth redirect lands from the identity provider's page: no header can ride on it by design.
_BROWSER_REDIRECT_PREFIXES = ("/api/mcp/oauth/callback/",)
_PARAM = re.compile(r"\{([^}:]+)(?::[^}]+)?\}")
_CHAT_WS = ("/api/ws", "/api/events", "/api/console")  # accept a token-bearing loopback client
# The contract for the ``?token=`` channel, owned by this test (not read from production): only a
# download URL opened outside the SPA may carry the token in its query string.
_QUERY_TOKEN_ROUTES = frozenset({"/api/files/download"})
# ``/api/peer/`` is opened only by a peer pass minted for this agent, never by the session token
# (``hermes_cli.dashboard_auth.peer_pass``, 3dbdf864026d). With no pass provider registered (this
# sandbox) it answers 404 ``peer_access_unavailable``, the same bit ``/api/status`` publishes as
# ``peer_access: 0``; with one, a missing or wrong pass is 401. Held to that by its own test below.
_PEER_PREFIX = "/api/peer/"
_PEER_REFUSALS = {401: "unauthenticated", 404: "peer_access_unavailable"}
# ``/api/pool/claim`` is opened only by an unclaimed warm-pool slot's ``HERMES_POOL_CLAIM_SECRET``
# launch secret, never by the dashboard session token (``hermes_cli.pool_claim``). On an ordinary
# instance (no launch secret, like this sandbox) it answers 404 ``{"detail": "Not Found"}`` for
# every credential. Held to that contract by its own test below.
_POOL_CLAIM_PATH = "/api/pool/claim"


def _concrete(path: str) -> str:
    return _PARAM.sub(lambda m: f"e2e-{m.group(1)}", path)


@pytest.fixture(scope="module")
def dash(tmp_path_factory: pytest.TempPathFactory):
    sb = H.make_sandbox(tmp_path_factory.mktemp("dash-auth"))
    d = H.Dashboard(sb, sb.root / "dashboard.log")
    try:
        yield d
    finally:
        d.close()
        sb.finish()


@pytest.fixture(scope="module")
def inventory(dash: H.Dashboard) -> dict:
    r = H.run_py(dash.sb, _INVENTORY)
    assert r.returncode == 0, r.stderr[-3000:]
    inv = json.loads(r.stdout.strip().splitlines()[-1])
    live = dash.http.get("/openapi.json").json().get("paths", {})
    http = {tuple(x) for x in inv["http"]}
    http |= {(m.upper(), p) for p, ops in live.items() for m in ops if m.upper() in {"GET", "POST", "PUT", "PATCH", "DELETE"}}
    inv["http"] = sorted(http)
    return inv


def _gated_http(inv: dict) -> list[tuple[str, str]]:
    public = set(inv["public"])
    return [(m, p) for m, p in inv["http"]
            if p.startswith("/api/") and p not in public and not p.startswith(_BROWSER_REDIRECT_PREFIXES)
            and not p.startswith(_PEER_PREFIX) and p != _POOL_CLAIM_PATH]


def _bad_credentials(dash: H.Dashboard, path: str) -> list[tuple[str, dict, dict]]:
    """``(label, headers, query)`` for every credential a caller without the token could send."""
    cases = [("no token", {}, {}),
             ("wrong token", {H.TOKEN_HEADER: "not-the-token"}, {}),
             ("wrong bearer", {"Authorization": "Bearer not-the-token"}, {}),
             ("wrong query token", {}, {"token": "not-the-token"})]
    if path not in _QUERY_TOKEN_ROUTES:
        cases.append(("real token in ?token= off the download route", {}, {"token": dash.token}))
    return cases


def test_every_api_route_refuses_missing_and_wrong_token(dash: H.Dashboard, inventory: dict) -> None:
    gated = _gated_http(inventory)
    assert len(gated) > 150, f"route inventory implausibly small ({len(gated)}): enumeration broke"
    leaks: list[str] = []
    for method, path in gated:
        url = _concrete(path)
        for label, headers, query in _bad_credentials(dash, path):
            r = dash.http.request(method, url, headers=headers, params=query,
                                  json={} if method != "GET" else None)
            if r.status_code != 401:
                leaks.append(f"{method} {path} ({label}) -> {r.status_code} {r.text[:120]!r}")
    assert not leaks, f"{len(leaks)} gated route(s) served a caller without the session token:\n  " + "\n  ".join(leaks[:40])
    assert dash.proc.poll() is None, "dashboard died during the unauthenticated sweep"
    # Control: the query channel is live where it belongs, so its refusal everywhere else is auth.
    for path in _QUERY_TOKEN_ROUTES:
        assert ("GET", path) in gated, f"{path} is no longer a gated GET route: {sorted(_QUERY_TOKEN_ROUTES)}"
        r = dash.http.get(path, params={"token": dash.token, "path": "e2e-missing"})
        assert r.status_code != 401, f"GET {path}?token=<real token> refused: {r.status_code} {r.text[:200]}"


def test_peer_route_refuses_every_credential_but_a_peer_pass(dash: H.Dashboard, inventory: dict) -> None:
    """The peer route's exemption from the sweep above is held to its own contract: every method,
    with every bad credential AND with the dashboard's real session token on each channel, is refused
    by the peer-pass check (never forwarded, never a 2xx/5xx from the api_server behind it)."""
    peer = [(m, p) for m, p in inventory["http"] if p.startswith(_PEER_PREFIX)]
    assert peer, f"no {_PEER_PREFIX} route mounted: the exemption is stale"
    real = [("real session token", {H.TOKEN_HEADER: dash.token}, {}),
            ("real token as bearer", {"Authorization": f"Bearer {dash.token}"}, {})]
    bad = []
    for method, path in peer:
        for label, headers, query in [*_bad_credentials(dash, path), *real]:
            r = dash.http.request(method, _concrete(path), headers=headers, params=query,
                                  json={} if method != "GET" else None)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code not in _PEER_REFUSALS or _PEER_REFUSALS[r.status_code] != body.get("error"):
                bad.append(f"{method} {path} ({label}) -> {r.status_code} {r.text[:120]!r}")
    assert not bad, "the peer route served or misanswered a caller without a peer pass:\n  " + "\n  ".join(bad)
    status = dash.http.get("/api/status").json()
    assert status.get("peer_access") == 0, f"404 answers but /api/status reports peer_access={status.get('peer_access')!r}"


def test_pool_claim_route_refuses_every_credential_on_ordinary_instance(dash: H.Dashboard, inventory: dict) -> None:
    """The warm-pool claim exemption is held to its own contract: on an ordinary instance without
    ``HERMES_POOL_CLAIM_SECRET``, every method with every bad credential AND with the dashboard's
    real session token answers 404 ``Not Found`` (never 2xx/409/5xx)."""
    pool_routes = [(m, p) for m, p in inventory["http"] if p == _POOL_CLAIM_PATH]
    assert pool_routes, f"no {_POOL_CLAIM_PATH} route mounted: the exemption is stale"
    real = [("real session token", {H.TOKEN_HEADER: dash.token}, {}),
            ("real token as bearer", {"Authorization": f"Bearer {dash.token}"}, {})]
    bad = []
    for method, path in pool_routes:
        for label, headers, query in [*_bad_credentials(dash, path), *real]:
            r = dash.http.request(method, _concrete(path), headers=headers, params=query,
                                  json={} if method != "GET" else None)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code != 404 or body.get("detail") != "Not Found":
                bad.append(f"{method} {path} ({label}) -> {r.status_code} {r.text[:120]!r}")
    assert not bad, "the pool-claim route answered on an ordinary instance:\n  " + "\n  ".join(bad)


def test_public_exemptions_hold_their_own_contract(dash: H.Dashboard, inventory: dict) -> None:
    """The allowlist is production's, so check what it grants: every public route is GET-only or
    refuses an uncredentialed call itself (401/403), and no public GET leaks a sandbox secret."""
    public = set(inventory["public"])
    routes = [(m, p) for m, p in inventory["http"] if p in public]
    assert any(m == "GET" for m, _ in routes), f"no public GET route mounted: {sorted(public)}"
    p = dash.sb.profiles["default"]
    secrets = {"provider key": p.provider_key, "config marker": p.marker, "session token": dash.token}
    bad = []
    for method, path in routes:
        r = dash.http.request(method, _concrete(path), json={} if method != "GET" else None)
        if method != "GET":
            if r.status_code not in (401, 403):
                bad.append(f"{method} {path} (public, no credential) -> {r.status_code} {r.text[:120]!r}")
            continue
        if r.status_code != 200:
            bad.append(f"GET {path} is declared public but answered {r.status_code}")
        bad += [f"GET {path} (public) leaked the {what}" for what, value in secrets.items() if value in r.text]
    assert not bad, "public allowlist grants more than read-only, secret-free access:\n  " + "\n  ".join(bad)


def test_scraped_token_opens_every_get_route(dash: H.Dashboard, inventory: dict) -> None:
    """Control: the 401s above are auth, not a dead router — the SPA's token passes every GET gate."""
    refused = []
    for method, path in _gated_http(inventory):
        # /api/auth/* returns the verified cookie-session identity; the loopback token carries none.
        if method != "GET" or path.startswith("/api/auth/"):
            continue
        r = dash.request("GET", _concrete(path))
        if r.status_code == 401:
            refused.append(f"GET {path}")
    assert not refused, f"routes refuse the dashboard's own token: {refused}"


def _ws_outcome(url: str, origin: str | None = None) -> str:
    """``accepted`` if the upgrade completes and the socket is not immediately closed with a 44xx
    policy code, else a refusal description."""
    headers = {"Origin": origin} if origin else None
    try:
        with connect(url, open_timeout=30, additional_headers=headers, max_size=None) as ws:
            try:
                ws.recv(timeout=1.5)
            except TimeoutError:
                return "accepted"
            except ConnectionClosed as exc:
                code = exc.rcvd.code if exc.rcvd else None
                return f"closed {code}" if code and 4400 <= code < 4500 else "accepted"
            return "accepted"
    except InvalidStatus as exc:
        return f"http {exc.response.status_code}"
    except ConnectionClosed as exc:
        return f"closed {exc.rcvd.code if exc.rcvd else '?'}"


def test_every_websocket_refuses_missing_wrong_and_cross_origin_credentials(dash: H.Dashboard, inventory: dict) -> None:
    ws_paths = inventory["ws"]
    assert set(_CHAT_WS) <= set(ws_paths) and "/api/pty" in ws_paths, ws_paths
    q = {"channel": "e2e-auth", "profile": None}
    leaks = []
    for path in ws_paths:
        for label, token in (("no token", None), ("wrong token", "not-the-token")):
            outcome = _ws_outcome(dash.ws_url(path, token=token, **q))
            if outcome == "accepted":
                leaks.append(f"{path} ({label}) accepted")
    for path in ("/api/pty", "/api/ws", "/api/console"):
        outcome = _ws_outcome(dash.ws_url(path, token=dash.token, **q), origin="http://evil.example")
        if outcome == "accepted":
            leaks.append(f"{path} (valid token, cross-origin page) accepted")
    assert not leaks, "websocket upgrade(s) accepted without a valid same-origin credential:\n  " + "\n  ".join(leaks)
    # Control: the same URLs with the scraped token open.
    for path in _CHAT_WS:
        assert _ws_outcome(dash.ws_url(path, token=dash.token, **q)) == "accepted", f"{path} refused the real token"
    log = Path(dash.log_path).read_text(encoding="utf-8", errors="replace")
    assert dash.token not in log, "the session token was written to the dashboard log"
