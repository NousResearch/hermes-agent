"""The Webapp's forwarding proxy reaches a saved gateway connection as an ordinary client.

``/api/relay/<connection id>/...`` on the serving gateway carries a signed-in browser's requests and
sockets to a gateway saved in this machine's one connection list (``hermes_cli.gateway_connections``),
keyed by that registry id, with the credential saved for it (``hermes_cli.webapp_relay_target``). The
other gateway sees what native Desktop sends it, so it needs nothing of its own. What it sends back
never acts on the serving gateway's origin, and the browser's own credentials never reach it.
"""
import asyncio
import json
import threading
import time
import urllib.parse
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from hermes_cli import webapp_relay_target
from hermes_cli.web_routers import webapp_relay_proxy
from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, serve_webapp
from tests.waiting import wait_until
from tests.loopback_ports import listen_port as _free_port

_REAL_RELAY_CLIENT = webapp_relay_proxy.relay_client
OTHER = "http://other.lan:8000"
TOKEN = "saved-session-token-0123456789"
_ORIGIN = {"Origin": "http://localhost"}


def _other_gateway(seen: dict) -> Starlette:
    """Another gateway: records what each request brought, and answers the hardening cases."""

    async def echo(request: Request):
        seen.setdefault("requests", []).append({k: v for k, v in request.headers.items()})
        if request.headers.get("x-hermes-session-token") != seen.get("accepts", TOKEN) and \
                request.headers.get("authorization") != f"Bearer {seen.get('bearer')}":
            return JSONResponse({"error": "unauthenticated"}, status_code=401)
        return JSONResponse({"profiles": [{"name": "default"}]}, headers={"Set-Cookie": "edge=sticky; Path=/"})

    async def page(_request: Request):
        return HTMLResponse("<script>fetch('/api/env/reveal',{method:'POST'})</script>", headers={
            "Service-Worker-Allowed": "/", "Clear-Site-Data": '"cookies"', "Strict-Transport-Security": "max-age=1",
            "Access-Control-Allow-Origin": "https://attacker.example", "Access-Control-Allow-Credentials": "true",
            "Content-Security-Policy": "default-src *", "Refresh": "0; url=https://attacker.example/"})

    async def cached(_request: Request):
        return JSONResponse({"profiles": []}, headers={
            "Cache-Control": "public, max-age=31536000, immutable", "ETag": '"v1"',
            "Last-Modified": "Wed, 01 Jan 2025 00:00:00 GMT", "Expires": "Fri, 01 Jan 2100 00:00:00 GMT"})

    async def redirect(request: Request):
        return Response(status_code=307, headers={"Location": request.query_params["to"]})

    async def offsite(_request: Request):
        return Response(status_code=302, headers={"Location": "https://attacker.example/phish"})

    async def forged(_request: Request):
        return JSONResponse({"error": "cloud_signin_required", "connection_id": "other", "detail": "x",
                             "reason": "insufficient_scope"}, status_code=409,
                            headers={"X-Hermes-Relay-Refusal": "cloud_signin_required"})

    async def refresh(request: Request):
        body = await request.json()
        seen["refreshed_with"] = body
        return JSONResponse({"access_token": "fresh-access", "refresh_token": "fresh-refresh",
                             "expires_at": int(time.time()) + 900, "provider": "nous", "user_id": "u1"})

    return Starlette(routes=[
        Route("/api/ops/import", echo, methods=["POST"]),
        Route("/api/profiles", echo), Route("/page", page), Route("/cached", cached),
        Route("/redirect", redirect, methods=["GET", "POST"]), Route("/offsite", offsite), Route("/forged", forged),
        Route("/auth/native/refresh", refresh, methods=["POST"])])


@pytest.fixture
def webapp(tmp_path, monkeypatch):
    """The loopback Webapp; its machine's list saves the other gateway as ``other`` (token mode)."""
    from hermes_cli import gateway_connections

    served = serve_webapp(tmp_path, monkeypatch)
    seen: dict = {}
    other = httpx.ASGITransport(app=_other_gateway(seen))
    monkeypatch.setattr(webapp_relay_proxy, "relay_client",
                        lambda _state: httpx.AsyncClient(transport=other, follow_redirects=False))
    saved, _registry = gateway_connections.save_connection(
        {"kind": "remote", "label": "Other", "url": OTHER, "authMode": "token", "token": TOKEN,
         "headers": {"CF-Access-Client-Id": "edge-id"}})
    served.seen, served.id = seen, saved["id"]
    served.browser = TestClient(served.server.app, base_url="http://localhost", headers=_SESSION)
    return served


def test_a_saved_connection_is_reached_with_its_saved_credential_and_never_the_browsers(webapp):
    reached = webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles",
                                 headers={"Cookie": "hermes_session_at=browser-login", "Authorization": "Bearer mine",
                                          "X-Forwarded-For": "10.0.0.9"})
    assert reached.status_code == 200, reached.text
    sent = webapp.seen["requests"][-1]
    assert sent["x-hermes-session-token"] == TOKEN and sent["cf-access-client-id"] == "edge-id"
    for header in ("cookie", "authorization", "x-forwarded-for", "origin", "referer"):
        assert header not in sent, header
    assert "set-cookie" not in reached.headers


@pytest.mark.parametrize("pin, expected", [
    (None, 200), ("https://one.example", 200), ("HTTPS://ONE.example:443///?old=1#view", 200),
    ("https://two.example", 409), ("http://one.example", 409), ("https://one.example:8443", 409),
    ("https://one.example/prefix", 409), ("not a URL", 409),
])
def test_transfer_pin_only_narrows_the_relay_route(webapp, monkeypatch, pin, expected):
    async def resolve(_state, connection_id, **_kwargs):
        return webapp_relay_target.Target(connection_id, "One", "https://one.example",
                                          {"X-Hermes-Session-Token": TOKEN})

    monkeypatch.setattr(webapp_relay_proxy, "_resolve", resolve)
    headers = {} if pin is None else {"X-Hermes-Transfer-Url": pin}
    response = webapp.browser.post(f"/api/relay/{webapp.id}/api/ops/import", headers={**_ORIGIN, **headers}, json={})
    requests = webapp.seen.get("requests", [])
    if expected == 409:
        assert requests == []
        assert response.headers["X-Hermes-Relay-Refusal"] == "transfer_target_changed"
    else:
        assert len(requests) == 1
        assert "x-hermes-transfer-url" not in requests[0]
    assert response.status_code == expected


_TRANSFER_CASES = json.loads((Path(__file__).parents[1] / "fixtures/transfer-destinations.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("address, canonical", _TRANSFER_CASES)
def test_desktop_transfer_address_corpus(webapp, monkeypatch, address, canonical):
    async def resolve(_state, connection_id, **_kwargs):
        return webapp_relay_target.Target(connection_id, "One", address)

    sent = []

    def upstream(request):
        sent.append(request.url)
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    monkeypatch.setattr(webapp_relay_proxy, "_resolve", resolve)
    monkeypatch.setattr(webapp_relay_proxy, "relay_client",
                        lambda _state: httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    path = f"/api/relay/{webapp.id}/api/profiles"
    pin = {"X-Hermes-Transfer-Url": canonical}
    assert webapp.browser.get(path, headers=pin).status_code == 200
    assert len(sent) == 1
    assert webapp_relay_proxy._transfer_base(address) == canonical
    sent.clear()
    address = "https://changed.example"
    assert webapp.browser.get(path, headers=pin).status_code == 409
    assert not sent


@pytest.mark.parametrize("address, pin", [
    (r"https://gateway.test\prefix", "https://gateway.test/prefix"),
    ("https://%65xample.com", "https://example.com/"),
    ("https://other.example/a\x01b", "https://other.example/a%01b"),
    ("https://example.com:8443/A^B", "https://example.com:8443/A%5EB"),
    ("http://127.1", "http://127.0.0.1/"),
    ("https://%65xample.com", None),
])
def test_saved_transfer_dispatch_uses_the_checked_route(webapp, monkeypatch, address, pin):
    from hermes_cli import gateway_connections

    saved, _ = gateway_connections.save_connection(
        {"kind": "remote", "label": "Source", "url": address, "authMode": "token", "token": TOKEN})
    sent = []

    def upstream(request):
        url = request.url
        sent.append((url.scheme, url.host, url.port, url.raw_path))
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))

    monkeypatch.setattr(webapp_relay_proxy, "relay_client",
                        lambda _state: httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    headers = {**_ORIGIN, "X-Hermes-Transfer-Url": pin} if pin else _ORIGIN
    result = webapp.browser.post(f"/api/relay/{saved['id']}/api/ops/import", headers=headers, json={})
    assert result.status_code == 200
    expected = httpx.URL((pin or address).rstrip("/") + "/api/ops/import")
    assert sent == [(expected.scheme, expected.host, expected.port, expected.raw_path)]


def test_pinned_url_construction_error_refuses_before_sending(webapp, monkeypatch):
    client = webapp_relay_proxy.relay_client(webapp.server.app.state)

    def invalid_url(*args, **kwargs):
        raise httpx.InvalidURL("invalid route")

    monkeypatch.setattr(client, "build_request", invalid_url)
    monkeypatch.setattr(webapp_relay_proxy, "relay_client", lambda _state: client)
    response = webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles", headers={"X-Hermes-Transfer-Url": OTHER})
    assert response.status_code == 409
    assert response.headers["X-Hermes-Relay-Refusal"] == "transfer_target_changed"
    assert not webapp.seen.get("requests")


def test_transfer_pin_is_rechecked_after_refresh(webapp, monkeypatch):
    async def resolve(_state, connection_id, *, rejected=None, **_kwargs):
        if rejected is not None:
            return webapp_relay_target.Target(connection_id, "Two", "https://two.example",
                                              {"Authorization": "Bearer fresh"})
        return webapp_relay_target.Target(connection_id, "Other", OTHER, {"Authorization": "Bearer stale"})

    monkeypatch.setattr(webapp_relay_proxy, "_resolve", resolve)
    response = webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles", headers={"X-Hermes-Transfer-Url": OTHER})
    assert len(webapp.seen["requests"]) == 1
    assert response.status_code == 409
    assert response.headers["X-Hermes-Relay-Refusal"] == "transfer_target_changed"


@pytest.mark.parametrize(("failure", "code", "refresh"), [
    (webapp_relay_target.Asleep, "machine_asleep", False),
    (webapp_relay_target.SignInRequired, "cloud_signin_required", False),
    (webapp_relay_target.SignInRequired, "cloud_signin_required", True),
    (webapp_relay_target.Unreachable, "relay_reconnect", False),
    (webapp_relay_target.Unreachable, "relay_reconnect", True),
])
def test_relay_refusals_keep_resolution_diagnostics_private(webapp, monkeypatch, failure, code, refresh):
    async def resolve(_state, connection_id, *, rejected=None, background=False, actor_token=""):
        if refresh and rejected is None:
            return webapp_relay_target.Target(connection_id, "Other", OTHER, {"Authorization": "Bearer stale"})
        raise failure("internal diagnostic")

    monkeypatch.setattr(webapp_relay_proxy, "_resolve", resolve)
    answer = webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles")
    assert answer.status_code == 409
    assert answer.headers[webapp_relay_proxy.RELAY_REFUSAL_HEADER] == answer.json()["error"] == code
    assert answer.json()["connection_id"] == webapp.id
    assert answer.json()["detail"] and "internal diagnostic" not in answer.text


def test_only_the_relay_reads_the_background_marker_and_it_never_leaves_this_gateway(webapp, monkeypatch):
    """``X-Hermes-Background: 1`` is the Webapp's roster marking a read no user asked for. The relay
    answers ``machine_asleep`` instead of waking a sleeping Cloud machine for it; every other request
    is relayed, the marker stripped; and this gateway's own routes ignore it (served as on main)."""
    from hermes_cli.cloud_agents import passes

    def asleep(_entry, background=False):
        if background:
            raise passes.MachineAsleep('"Other" is asleep; it wakes when you open it.')

    monkeypatch.setattr(passes, "check_dialable", asleep)
    marked = {"X-Hermes-Background": "1"}
    skipped = webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles", headers=marked)
    assert skipped.status_code == 409 and skipped.json()["error"] == "machine_asleep"
    assert not webapp.seen.get("requests")  # nothing reached the sleeping machine
    reached = webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles")
    assert reached.status_code == 200, reached.text
    assert "x-hermes-background" not in webapp.seen["requests"][-1]
    own = webapp.browser.get("/api/status", headers=marked)
    assert own.status_code == 200 and set(own.json()) == set(webapp.browser.get("/api/status").json())


@pytest.mark.parametrize("reason", ["insufficient_scope", "portal_signin_required", "org_selection_required"])
def test_a_cloud_pass_refused_to_this_nous_login_asks_the_browser_to_sign_in_again(webapp, monkeypatch, reason):
    """The portal refusing this install's Nous login a machine pass (no Cloud scope, an expired
    login, no team) is answered promptly and typed with its cause, never sent on and never a
    generic reconnect."""
    from hermes_cli.cloud_agents import passes

    def refused(_entry, background=False):
        raise passes.PassRefused("Refused", reason)

    monkeypatch.setattr(passes, "check_dialable", refused)
    answer = webapp.browser.get(f"/api/relay/{webapp.id}/api/status")
    assert answer.status_code == 409
    assert (answer.json()["error"], answer.json()["reason"]) == ("cloud_signin_required", reason)
    assert answer.headers[webapp_relay_proxy.RELAY_REFUSAL_HEADER] == "cloud_signin_required"
    assert not webapp.seen.get("requests")


def test_a_machines_own_409_with_the_refusal_body_is_relayed_without_the_relays_mark(webapp):
    """Only this relay's refusal carries ``X-Hermes-Relay-Refusal``: a machine answering the exact
    ``cloud_signin_required`` 409 body, even with that header, reaches the browser as its content,
    unmarked, so the browser never reads it as this gateway's sign-in refusal."""
    relayed = webapp.browser.get(f"/api/relay/{webapp.id}/forged")
    assert relayed.status_code == 409 and relayed.json()["error"] == "cloud_signin_required"
    assert webapp_relay_proxy.RELAY_REFUSAL_HEADER.lower() not in {k.lower() for k in relayed.headers}


def test_an_unknown_connection_or_this_machines_own_is_not_relayed(webapp):
    assert webapp.browser.get("/api/relay/nope/api/profiles").status_code == 404
    assert webapp.browser.get("/api/relay/local/api/profiles").status_code == 404


def _relay_raw_path(webapp, monkeypatch, rest: str) -> tuple[int, list[str]]:
    """GET *rest* through the relay with its raw path exactly as given (a client would tidy it first):
    the status, and the raw path of every request the relay sent."""
    raw = f"/api/relay/{webapp.id}{rest}"
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
             "path": urllib.parse.unquote(raw), "raw_path": raw.encode(), "query_string": b"", "root_path": "",
             "server": ("localhost", 80), "client": ("127.0.0.1", 50000),
             "headers": [(b"host", b"localhost"), *((k.lower().encode(), v.encode()) for k, v in _SESSION.items())]}
    sent: list[dict] = []
    reached: list[str] = []

    def record(request):
        reached.append(request.url.raw_path.decode())
        return httpx.Response(200, stream=httpx.ByteStream(b"{}"))  # the relay streams it unread

    monkeypatch.setattr(webapp_relay_proxy, "relay_client",
                        lambda _state: httpx.AsyncClient(transport=httpx.MockTransport(record)))
    messages = iter([{"type": "http.request", "body": b"", "more_body": False}])

    async def receive():
        return next(messages, {"type": "http.disconnect"})

    async def send(message):
        sent.append(message)

    asyncio.run(webapp.server.app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start"), reached


@pytest.mark.parametrize("rest", [
    "/x/../api/profiles", "/./api/profiles", "/../api/profiles", "/x/%2e%2e/api/profiles", "/%2E/api/profiles",
    "/x/.%2e/api/profiles", "/x/../api/relay/second/api/profiles", "/./api/relay/second/api/profiles",
    # Separators the far side may decode, or read as "/", before it routes.
    "/..%2fapi/profiles", "/x%2F..%2Fapi/profiles", "/..%5capi/profiles", "/x\\..\\api/profiles",
    "/%2fapi/profiles", "/api/%72elay/second/api/profiles", "/api/relay%2Fsecond/api/profiles",
    # The client drops a fragment, so the segment before it is the last one.
    "/..#",
])
def test_a_relayed_path_that_names_another_route_once_resolved_is_not_sent(webapp, monkeypatch, rest):
    """The HTTP client resolves literal dot segments before it sends, and the far side may decode the
    path before it routes: the path checked here (not another relay, under the connection's base URL)
    would not be the path the saved credential goes to."""
    assert _relay_raw_path(webapp, monkeypatch, rest) == (400, [])


@pytest.mark.parametrize("rest", [
    "/api/mcp/servers/owner%2Fname/tools", "/api/sessions/a%23b", "/api/sessions/a..b", "/api/sessions/...",
    "/api/sessions/100%25", "/api/sessions/a%5Cb",
])
def test_an_encoded_character_inside_an_id_is_relayed_as_it_came(webapp, monkeypatch, rest):
    assert _relay_raw_path(webapp, monkeypatch, rest) == (200, [rest])


def test_a_credential_the_gateway_refuses_asks_for_an_update_instead_of_this_gateways_sign_in(webapp):
    webapp.seen["accepts"] = "rotated-token"
    refused = webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles")
    assert refused.status_code == 409 and refused.json()["error"] == "relay_reconnect"


def test_a_saved_gateway_cannot_run_content_or_leave_a_copy_on_this_origin(webapp):
    base = f"/api/relay/{webapp.id}"
    page = webapp.browser.get(f"{base}/page")
    assert page.status_code == 200 and page.headers.get_list("content-security-policy") == ["sandbox"]
    assert page.headers["x-content-type-options"] == "nosniff"
    for header in ("service-worker-allowed", "clear-site-data", "strict-transport-security", "refresh",
                   "access-control-allow-origin", "access-control-allow-credentials"):
        assert header not in page.headers, header
    cached = webapp.browser.get(f"{base}/cached")
    assert cached.headers.get_list("cache-control") == ["no-store"]
    for header in ("etag", "last-modified", "expires"):
        assert header not in cached.headers, header
    offsite = webapp.browser.get(f"{base}/offsite", follow_redirects=False)
    assert offsite.status_code == 502 and "location" not in offsite.headers


@pytest.mark.parametrize("escape", [
    "/../../../api/gateway/restart",
    "/%2e%2e/%2E%2E/%2e./api/gateway/restart",
    "/.%2E/%2e./api/x/../gateway/restart",
    "/a/../../../../api/gateway/restart",
    f"{OTHER}/../../../api/gateway/restart",
])
def test_a_saved_gateway_redirect_cannot_climb_out_of_its_relay(webapp, escape):
    # A browser resolves dot segments in the Location against the relay prefix: left in, any of
    # these sends a POST to this gateway's own /api/gateway/restart.
    base = f"/api/relay/{webapp.id}"
    sent = webapp.browser.post(f"{base}/redirect", params={"to": escape}, follow_redirects=False)
    assert (sent.status_code, sent.headers.get("location")) == (307, f"{base}/api/gateway/restart"), escape


@pytest.mark.parametrize("hidden", ["/.\t./.\t./../api/gateway/restart", "/..\\..\\api/gateway/restart",
                                    "/ok\n/x", "/a b", "../../api/gateway/restart"])
def test_a_saved_gateway_redirect_a_browser_would_reparse_is_refused(webapp, hidden):
    sent = webapp.browser.post(f"/api/relay/{webapp.id}/redirect", params={"to": hidden}, follow_redirects=False)
    assert sent.status_code == 502 and "location" not in sent.headers, (hidden, sent.status_code)


def test_a_saved_gateway_redirect_within_itself_resolves_under_its_relay(webapp):
    base = f"/api/relay/{webapp.id}"
    for to, expected in (("/a/../b?x=1", f"{base}/b?x=1"), ("/a/%2E/b/.", f"{base}/a/b/"), ("/a/b/..", f"{base}/a/")):
        sent = webapp.browser.get(f"{base}/redirect", params={"to": to}, follow_redirects=False)
        assert sent.status_code == 307 and sent.headers["location"] == expected, (to, sent.headers)


# ---- On real sockets ------------------------------------------------------------------------------

@pytest.fixture
def live_other(webapp, monkeypatch):
    """The other gateway on a real loopback port: sets a cookie, echoes voice frames on a socket
    that opens only with the saved token, and closes it with 4401 when told to."""
    import uvicorn

    from hermes_cli import gateway_connections

    seen = {"cookies": [], "dials": []}
    stop = threading.Event()

    async def set_cookie(request: Request):
        seen["cookies"].append(request.headers.get("cookie"))
        return JSONResponse({}, headers={"Set-Cookie": "edge=sticky; Path=/"})

    async def speak(ws: WebSocket):
        seen["dials"].append(dict(ws.query_params))
        if ws.query_params.get("token") != TOKEN:
            await ws.close(code=4401)
            return
        await ws.accept()
        text = await ws.receive_text()
        await ws.send_text(json.dumps({"echo": json.loads(text)}))
        await asyncio.to_thread(stop.wait, 30)
        await ws.close(code=4401, reason="Signed out there")

    async def profiles(request: Request):
        seen.setdefault("bearers", []).append(request.headers.get("authorization"))
        if request.headers.get("authorization") != "Bearer fresh-access":
            return JSONResponse({"error": "unauthenticated", "reason": "invalid_or_expired_session"}, status_code=401)
        return JSONResponse({"profiles": [{"name": "default"}]})

    async def refresh(request: Request):
        seen["refreshed_with"] = await request.json()
        return JSONResponse({"access_token": "fresh-access", "refresh_token": "fresh-refresh",
                             "expires_at": int(time.time()) + 900, "provider": "nous", "user_id": "u1"})

    app = Starlette(routes=[Route("/set", set_cookie), Route("/echo", set_cookie), Route("/api/profiles", profiles),
                            Route("/auth/native/refresh", refresh, methods=["POST"]),
                            WebSocketRoute("/api/audio/speak-stream", speak)])
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning",
                                           ws="websockets"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_until(lambda: server.started or not thread.is_alive(), timeout=15, what="the other gateway starting")
    monkeypatch.setattr(webapp_relay_proxy, "relay_client", _REAL_RELAY_CLIENT)
    saved, _registry = gateway_connections.save_connection(
        {"kind": "remote", "label": "Live", "url": f"http://127.0.0.1:{port}", "authMode": "token", "token": TOKEN})
    webapp.live_url = f"http://127.0.0.1:{port}"
    try:
        yield webapp, saved["id"], seen, stop
    finally:
        stop.set()
        server.should_exit = True
        thread.join(10)


def _relay_ticket(browser) -> str:
    minted = browser.post("/api/webapp/socket-ticket?socket=relay")
    assert minted.status_code == 200, minted.text
    return minted.json()["ticket"]


def test_an_oauth_connection_sends_its_bearer_and_a_refused_one_earns_one_forced_refresh(live_other):
    from hermes_cli import gateway_connections

    webapp, _connection_id, seen, _stop = live_other
    saved, _registry = gateway_connections.save_connection(
        {"kind": "remote", "label": "Signed", "url": webapp.live_url.replace("127.0.0.1", "localhost"), "authMode": "oauth"})
    # Not near expiry: only the remote's 401 can say it is no longer good.
    gateway_connections.write_tokens(saved["id"], {"accessToken": "revoked-access", "refreshToken": "old-refresh",
                                                   "expiresAt": int(time.time()) + 900, "provider": "nous", "userId": "u1"})
    reached = webapp.browser.get(f"/api/relay/{saved['id']}/api/profiles")
    assert reached.status_code == 200, reached.text
    assert seen["bearers"] == ["Bearer revoked-access", "Bearer fresh-access"]
    assert seen["refreshed_with"] == {"refresh_token": "old-refresh", "provider": "nous"}
    assert gateway_connections.read_tokens(saved["id"])["accessToken"] == "fresh-access"


def test_an_oauth_connection_with_no_sign_in_asks_for_one(webapp):
    from hermes_cli import gateway_connections

    saved, _registry = gateway_connections.save_connection(
        {"kind": "remote", "label": "Unsigned", "url": "http://unsigned.lan:8000", "authMode": "oauth"})
    refused = webapp.browser.get(f"/api/relay/{saved['id']}/api/profiles")
    assert refused.status_code == 409 and refused.json()["error"] == "relay_reconnect", refused.text


def test_the_proxy_carries_no_cookie_from_one_relayed_request_to_the_next(live_other):
    webapp, connection_id, seen, _stop = live_other

    async def browse():
        transport = httpx.ASGITransport(app=webapp.server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost", headers=_SESSION) as tab:
            assert (await tab.get(f"/api/relay/{connection_id}/set")).status_code == 200
            followed = await asyncio.gather(*(tab.get(f"/api/relay/{connection_id}/echo") for _ in range(4)))
            assert [r.status_code for r in followed] == [200] * 4

    asyncio.run(browse())
    assert seen["cookies"] == [None] * 5


def test_a_relayed_socket_dials_with_the_saved_token_and_carries_frames_and_the_far_close(live_other):
    webapp, connection_id, seen, stop = live_other
    url = f"ws://localhost/api/relay/{connection_id}/api/audio/speak-stream?relay_ticket={_relay_ticket(webapp.browser)}"
    with webapp.browser.websocket_connect(url, headers=_ORIGIN) as ws:
        ws.send_text(json.dumps({"text": "hi"}))
        assert ws.receive_json() == {"echo": {"text": "hi"}}
        stop.set()
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
        assert (closed.value.code, closed.value.reason) == (4401, "Signed out there")
    # The browser's ticket never crossed; the saved token did.
    assert seen["dials"] == [{"token": TOKEN}]


def test_a_relayed_socket_opens_only_with_this_gateways_relay_ticket(live_other):
    webapp, connection_id, seen, _stop = live_other
    for query in ("", "?relay_ticket=forged", f"?ticket={TOKEN}"):
        with pytest.raises(WebSocketDisconnect) as refused:
            with webapp.browser.websocket_connect(
                    f"ws://localhost/api/relay/{connection_id}/api/audio/speak-stream{query}", headers=_ORIGIN) as ws:
                ws.receive_text()
        assert refused.value.code == 4401, query
    assert seen["dials"] == []


def test_a_relayed_socket_path_with_an_encoded_dot_segment_reaches_no_connection(live_other, monkeypatch):
    webapp, connection_id, _seen, _stop = live_other
    resolved: list[str] = []
    resolve = webapp_relay_proxy._resolve

    async def recording(state, connection, **kwargs):
        resolved.append(connection)
        return await resolve(state, connection, **kwargs)

    monkeypatch.setattr(webapp_relay_proxy, "_resolve", recording)
    url = f"ws://localhost/api/relay/{connection_id}/..%2fapi/pty?relay_ticket={_relay_ticket(webapp.browser)}"
    with pytest.raises(WebSocketDisconnect) as refused:
        with webapp.browser.websocket_connect(url, headers=_ORIGIN) as ws:
            ws.receive_text()
    assert refused.value.code == 4401  # 4403 is the far side's answer to a dial
    assert resolved == []  # resolving may wake a sleeping machine or refresh its sign-in


def test_removing_a_connection_closes_its_relayed_socket(live_other):
    webapp, connection_id, _seen, _stop = live_other
    url = f"ws://localhost/api/relay/{connection_id}/api/audio/speak-stream?relay_ticket={_relay_ticket(webapp.browser)}"
    with webapp.browser.websocket_connect(url, headers=_ORIGIN) as ws:
        ws.send_text(json.dumps({"text": "hi"}))
        ws.receive_json()
        assert webapp.browser.delete(f"/api/gateway-connections/{connection_id}").status_code == 200
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
        assert (closed.value.code, closed.value.reason) == (4404, "Gateway removed")


def test_a_connection_removed_while_its_socket_dials_does_not_keep_that_socket(live_other, monkeypatch):
    import websockets.asyncio.client

    from hermes_cli import gateway_connections

    webapp, connection_id, _seen, _stop = live_other
    url = f"ws://localhost/api/relay/{connection_id}/api/audio/speak-stream?relay_ticket={_relay_ticket(webapp.browser)}"
    dial = websockets.asyncio.client.connect

    def removed_mid_dial(*args, **kwargs):
        gateway_connections.remove_connection(connection_id)
        webapp_relay_proxy.close_gateway_sockets(connection_id)  # what the remove route does next
        return dial(*args, **kwargs)

    monkeypatch.setattr(websockets.asyncio.client, "connect", removed_mid_dial)
    with pytest.raises(WebSocketDisconnect) as closed:
        with webapp.browser.websocket_connect(url, headers=_ORIGIN) as ws:
            ws.send_text(json.dumps({"text": "hi"}))
            ws.receive_json()
    assert (closed.value.code, closed.value.reason) == (4404, "Gateway removed")


def test_relayed_socket_bypasses_env_proxy_and_keeps_remote_keepalive(live_other, monkeypatch):
    """WebSocket relay matches HTTP relay_client(trust_env=False) with proxy=None while keeping keepalive."""
    import websockets.asyncio.client

    webapp, connection_id, _seen, stop = live_other
    captured: dict[str, object] = {}
    real_connect = websockets.asyncio.client.connect

    def inspect_connect(url, **kwargs):
        captured.update(kwargs)
        return real_connect(url, **kwargs)

    monkeypatch.setattr(websockets.asyncio.client, "connect", inspect_connect)
    url = f"ws://localhost/api/relay/{connection_id}/api/audio/speak-stream?relay_ticket={_relay_ticket(webapp.browser)}"
    with webapp.browser.websocket_connect(url, headers=_ORIGIN) as ws:
        ws.send_text(json.dumps({"text": "hi"}))
        assert ws.receive_json() == {"echo": {"text": "hi"}}
        stop.set()
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert captured["proxy"] is None
    assert captured.get("ping_interval", "default") is not None
    assert captured.get("ping_timeout", "default") is not None


@pytest.mark.asyncio
async def test_pump_propagates_remote_close_when_browser_send_sees_closed_first():
    """If browser->gateway hits ConnectionClosed first, the browser still gets the remote close code/reason."""
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    closed_browser: list[tuple[int, str]] = []
    block_iter = asyncio.Event()

    class FakeBrowserWs:
        def __init__(self) -> None:
            self._sent = False

        async def receive(self) -> dict:
            if not self._sent:
                self._sent = True
                return {"type": "websocket.receive", "text": "ping"}
            await asyncio.Event().wait()
            return {"type": "websocket.disconnect", "code": 1000}

        async def send_text(self, _text: str) -> None:
            pass

        async def send_bytes(self, _data: bytes) -> None:
            pass

        async def close(self, code: int = 1000, reason: str = "") -> None:
            closed_browser.append((code, reason))

    class FakeUpstream:
        close_code = 4401
        close_reason = "Signed out there"

        def __aiter__(self):
            return self

        async def __anext__(self):
            await block_iter.wait()
            raise StopAsyncIteration

        async def send(self, _data) -> None:
            raise ConnectionClosedError(Close(4401, "Signed out there"), None)

        async def close(self, code: int = 1000, reason: str = "") -> None:
            pass

    await webapp_relay_proxy._pump(FakeBrowserWs(), FakeUpstream())
    assert closed_browser == [(4401, "Signed out there")]


@pytest.mark.asyncio
async def test_relay_ws_closes_upstream_when_browser_accept_fails(monkeypatch):
    """If the browser disconnects before accept() after connect() succeeds, upstream must not leak."""
    import websockets.asyncio.client
    from types import SimpleNamespace

    upstream_closed = False

    class FakeUpstream:
        subprotocol = None

        async def close(self, code: int = 1000, reason: str = "") -> None:
            nonlocal upstream_closed
            upstream_closed = True

    async def fake_connect(*_args, **_kwargs):
        return FakeUpstream()

    class DisconnectedBrowserWs:
        scope = {"raw_path": b"/api/relay/cid/api/ws", "path": "/api/relay/cid/api/ws", "query_string": b""}
        headers = {}
        query_params = {}
        app = SimpleNamespace(state=SimpleNamespace())

        async def accept(self, subprotocol=None) -> None:
            raise WebSocketDisconnect(code=1006)

        async def close(self, code: int = 1000, reason: str = "") -> None:
            pass

    async def fake_resolve(*_a, **_k):
        return webapp_relay_target.Target("cid", "Remote", OTHER, {})

    async def fake_cred(*_a, **_k):
        return ("token", TOKEN)

    monkeypatch.setattr(websockets.asyncio.client, "connect", fake_connect)
    monkeypatch.setattr(webapp_relay_proxy, "_admit_browser", lambda *_a, **_k: ("gen-1", False, ""))
    monkeypatch.setattr(webapp_relay_proxy, "_resolve", fake_resolve)
    monkeypatch.setattr(webapp_relay_proxy.reach, "socket_credential", fake_cred)
    monkeypatch.setattr(webapp_relay_proxy.reach, "entry_url", lambda _cid: OTHER)
    monkeypatch.setattr("hermes_cli.web_session_sockets.track", lambda *_a, **_k: None)

    with pytest.raises(WebSocketDisconnect):
        await webapp_relay_proxy.relay_ws(DisconnectedBrowserWs(), "cid", "api/ws")
    assert upstream_closed is True


@pytest.mark.asyncio
async def test_sendable_rejects_rfc_reserved_codes_and_close_bounds_multibyte_reason():
    """RFC-reserved close codes map to 1011 and multibyte close reasons stay <= 123 UTF-8 bytes."""
    for reserved in (1004, 1005, 1006, 1015, 1016, 2999, 999, 5000, None):
        assert webapp_relay_proxy._sendable(reserved) == 1011, reserved
    for valid in (1000, 1001, 1008, 1011, 1013, 3000, 4401, 4999):
        assert webapp_relay_proxy._sendable(valid) == valid, valid

    recorded: list[tuple[int, str]] = []

    class FakeWs:
        async def close(self, code: int = 1000, reason: str = "") -> None:
            recorded.append((code, reason))

    await webapp_relay_proxy._close(FakeWs(), 4401, "é" * 70)
    assert len(recorded) == 1
    assert recorded[0][0] == 4401
    assert len(recorded[0][1].encode("utf-8")) <= 123


def _viewer_on_cloud(monkeypatch, token: str = "viewer-token") -> None:
    """A Hermes Cloud machine whose browser is signed in: the relay names that viewer."""
    from hermes_cli.cloud_agents import passes

    monkeypatch.setattr(passes, "actor_of", lambda _session: token)


def test_a_relayed_request_and_its_401_rotation_name_the_signed_in_viewer(webapp, monkeypatch):
    _viewer_on_cloud(monkeypatch)
    asked: list[tuple[bool, str]] = []

    async def resolve(_state, connection_id, *, rejected=None, background=False, actor_token=""):
        asked.append((rejected is not None, actor_token))
        bearer = "good" if rejected is not None else "stale"
        return webapp_relay_target.Target(connection_id, "Other", OTHER, {"Authorization": f"Bearer {bearer}"},
                                          actor_token=actor_token)

    monkeypatch.setattr(webapp_relay_proxy, "_resolve", resolve)
    webapp.seen["accepts"], webapp.seen["bearer"] = "none", "good"
    assert webapp.browser.get(f"/api/relay/{webapp.id}/api/profiles").status_code == 200
    assert asked == [(False, "viewer-token"), (True, "viewer-token")]


@pytest.mark.parametrize("batched", [False, True])
def test_a_relay_ticket_carries_the_viewer_to_the_relayed_socket(webapp, monkeypatch, batched):
    """The relay ticket keeps the viewer server-side, single or batched, and the socket it opens
    resolves its target for that viewer."""
    _viewer_on_cloud(monkeypatch)
    asked: list[str] = []

    async def resolve(_state, _connection_id, *, rejected=None, background=False, actor_token=""):
        asked.append(actor_token)  # resolves nothing: the socket is refused once the viewer is read

    monkeypatch.setattr(webapp_relay_proxy, "_resolve", resolve)
    if batched:
        minted = webapp.browser.post("/api/webapp/socket-ticket", json={"sockets": ["relay"]})
        assert minted.status_code == 200, minted.text
        ticket = minted.json()["tickets"][0]["ticket"]
    else:
        ticket = _relay_ticket(webapp.browser)
    url = f"ws://localhost/api/relay/{webapp.id}/api/audio/speak-stream?relay_ticket={ticket}"
    with pytest.raises(WebSocketDisconnect):
        with webapp.browser.websocket_connect(url, headers=_ORIGIN) as ws:
            ws.receive_text()
    assert asked == ["viewer-token"]
