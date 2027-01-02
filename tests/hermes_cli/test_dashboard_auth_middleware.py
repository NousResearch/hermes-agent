"""End-to-end behavioural tests for the dashboard auth gate.

Uses ``StubAuthProvider`` so the OAuth round trip can complete in-process
without any external IDP.  Exercises:

  * `/api/status` flips from public (loopback) to gated (auth_required)
  * `/` redirects to /login when no cookie present
  * `/api/auth/providers` is the public bootstrap endpoint
  * `/login` renders HTML listing all providers
  * /assets/* still passes through unauthenticated
  * Full /auth/login → /auth/callback → / round trip with the stub
  * Invalid / missing cookies return 401 (api) or 302 (html)
  * Zero-providers + gate-on fails closed
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth.cookies import SESSION_AT_COOKIE
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider


@pytest.fixture
def gated_app():
    """Configure web_server.app for gated mode + register the stub provider."""
    clear_providers()
    register_provider(StubAuthProvider())
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.bound_host = "fly-app.fly.dev"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True
    # Use https base_url so cookies pick up Secure flag and host_header
    # matches the bound interface.
    client = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    yield client
    clear_providers()
    web_server.app.state.bound_host = prev_host
    web_server.app.state.bound_port = prev_port
    web_server.app.state.auth_required = prev_required


# ---------------------------------------------------------------------------
# Allowlist (public) routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "next_value",
    [
        "<script>alert(1)</script>",
        "javascript:alert(1)",
        "../../etc/passwd",
        "canary\r\nSet-Cookie: injected=1",
    ],
)
def test_empty_provider_login_page_is_safe_through_real_route(
    gated_app, next_value
):
    clear_providers()

    response = gated_app.get("/login", params={"next": next_value})

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "no-store" in response.headers["cache-control"]
    assert "Sign-in unavailable" in response.text
    assert "username/password provider" in response.text
    assert "OAuth provider" in response.text
    assert "--insecure" not in response.text
    assert next_value not in response.text


@pytest.mark.parametrize("path, expected", [
    # A public page matches itself; the query string is not part of the path.
    ("/api/auth/providers?lang=en", 200),
    # Anything longer than a public page goes through the sign-in check.
    ("/api/auth/providers-extra", 401),
    ("/login/", 302),
    ("/favicon.icox", 302),
    # A ``/``-terminated entry still covers its children (404: no flow with that state).
    ("/api/mcp/oauth/callback/example?state=expired", 404),
])
def test_public_pages_match_exactly_but_mounts_allow_children(gated_app, path, expected):
    response = gated_app.get(path, follow_redirects=False)
    assert response.status_code == expected
    if expected == 302:  # Sent to sign in (one provider: straight to its login).
        assert response.headers["location"].startswith("/auth/login")


def test_gated_status_is_public(gated_app):
    """``/api/status`` MUST be public under the OAuth gate.

    Regression guard for the wildcard-subdomain rollout: NAS
    (``fly-provider.ts`` ``getInstanceRuntimeStatus``) hits
    ``/api/status`` without a cookie as its sole liveness probe. A 401
    here surfaces every healthy agent as STARTING/down in the portal
    UI. The endpoint returns only version + gateway/auth-gate metadata
    (no user data, no session content), so it stays in the shared
    ``PUBLIC_API_PATHS`` allowlist under both the legacy ``_SESSION_TOKEN``
    gate and the OAuth gate.

    The body also reports the gate's shape (``auth_required``,
    ``auth_providers``) so the SPA's StatusPage and external monitors
    can distinguish loopback / gated / no-providers without a separate
    round trip.
    """
    r = gated_app.get("/api/status")
    assert r.status_code == 200, (
        f"Expected 200, got {r.status_code}: {r.text}"
    )
    body = r.json()
    assert body["auth_required"] is True
    assert "version" in body
    assert "gateway_state" in body


@pytest.mark.parametrize("path", [
    "/api/health",
    "/api/config/defaults",
    "/api/config/schema",
    "/api/model/info",
    "/api/dashboard/themes",
    "/api/dashboard/plugins",
])
def test_other_public_api_paths_are_public_under_gate(gated_app, path):
    """The remaining ``PUBLIC_API_PATHS`` entries must also bypass the
    gate. They're documented as non-sensitive read-only endpoints that
    the SPA pre-loads before login (themes, config schema, model
    metadata). A 401 / 302-to-login here would block the dashboard
    shell from rendering pre-auth.

    Accept any non-auth-failure status: 200 when the route succeeds,
    or any route-specific error (e.g. 400 / 404 / 500 from a missing
    dependency) — but NEVER 401, and NEVER a 302 to ``/login``.
    """
    r = gated_app.get(path, follow_redirects=False)
    assert r.status_code != 401, (
        f"{path} returned 401 under the OAuth gate — should be public"
    )
    if r.status_code == 302:
        location = r.headers.get("location", "")
        assert "/login" not in location, (
            f"{path} redirected to {location} — should be public, "
            "not bounced to /login"
        )


@pytest.mark.parametrize("gated", [True, False], ids=["sign-in-gate", "session-token"])
def test_the_route_map_is_served_to_authenticated_callers_only(gated_app, monkeypatch, tmp_path, gated):
    """The OpenAPI document (every route, installed plugins' included) follows the ``/api/`` rule on
    both gates. FastAPI's root documents are gone, so ``/docs`` is the dashboard's own page."""
    (tmp_path / "index.html").write_text("<html><head></head><body>spa-page</body></html>", encoding="utf-8")
    monkeypatch.setattr(web_server.app.state, "web_dist", tmp_path, raising=False)
    monkeypatch.setattr(web_server.app.state, "auth_required", gated)

    assert gated_app.get("/api/openapi.json").status_code == 401
    if gated:
        _complete_stub_login(gated_app)
    else:
        for path in ("/openapi.json", "/docs", "/redoc", "/docs/oauth2-redirect"):
            anonymous = gated_app.get(path)
            assert "/api/status" not in anonymous.text and "openapi" not in anonymous.text.lower(), path
        gated_app.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN

    assert "/api/status" in gated_app.get("/api/openapi.json").json()["paths"]
    assert "spa-page" in gated_app.get("/docs").text


def test_plugin_assets_pass_gate_while_api_stays_gated(gated_app):
    """Plugin JS/CSS bundles are mounted at ``/dashboard-plugins/*`` and loaded
    by the SPA via ``<script src>`` / ``<link href>`` tags, which cannot carry
    session cookies — so every plugin asset request must bypass the OAuth gate
    and reach ``serve_plugin_asset`` (which enforces its own suffix allowlist
    and traversal guard). Meanwhile a non-public ``/api/*`` request must still
    401, proving the gate itself is intact.
    """
    r = gated_app.get("/dashboard-plugins/some-plugin/index.js", follow_redirects=False)
    assert r.status_code != 401, (
        "/dashboard-plugins/ returned 401 under the OAuth gate — plugin "
        "assets are loaded by script/link tags and must be public"
    )
    if r.status_code == 302:
        location = r.headers.get("location", "")
        assert "/login" not in location, (
            f"/dashboard-plugins/ redirected to {location} — plugin assets "
            "must reach serve_plugin_asset, not the login page"
        )
    r2 = gated_app.get("/api/auth/me", follow_redirects=False)
    assert r2.status_code == 401, (
        "/api/auth/me should still be gated"
    )


@pytest.mark.parametrize("gated", [True, False], ids=["sign-in-gate", "session-token"])
def test_config_schema_names_the_owners_providers_to_verified_callers_only(gated_app, monkeypatch, gated):
    """``/api/config/schema`` stays public, but provider names from config.yaml are the owner's data:
    a signed-out caller reads the built-in options, and its ``?profile=`` cannot probe which exist."""
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(
        "tts:\n  providers:\n    mycompany-voice: {type: command, command: 'true'}\n", encoding="utf-8")
    monkeypatch.setattr(web_server.app.state, "auth_required", gated)

    def voices(url="/api/config/schema"):
        response = gated_app.get(url)
        assert response.status_code == 200, response.text
        return response.json()["fields"]["tts.provider"]["options"]

    anonymous = voices()
    assert "edge" in anonymous and "mycompany-voice" not in anonymous
    assert voices("/api/config/schema?profile=no-such-profile") == anonymous
    if gated:
        _complete_stub_login(gated_app)
    else:
        gated_app.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    assert "mycompany-voice" in voices()


def _schema_voices(response):
    assert response.status_code == 200, response.text
    return response.json()["fields"]["tts.provider"]["options"]


def test_config_schema_refreshes_an_expired_login_instead_of_answering_signed_out(gated_app):
    """A client keeps the schema it got, so an expired login must not read as signed out here: its
    cookies are refreshed, and one that cannot be refreshed gets the gate's 401."""
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(
        "tts:\n  providers:\n    mycompany-voice: {type: command, command: 'true'}\n", encoding="utf-8")

    _complete_stub_login(gated_app)
    for cookie in list(gated_app.cookies.jar):  # the browser drops the access cookie when it expires
        if SESSION_AT_COOKIE in cookie.name:
            gated_app.cookies.jar.clear(cookie.domain, cookie.path, cookie.name)
    refreshed = gated_app.get("/api/config/schema")
    assert "mycompany-voice" in _schema_voices(refreshed)
    assert any(SESSION_AT_COOKIE in value for value in refreshed.headers.get_list("set-cookie"))

    gated_app.cookies.clear()
    bearer = gated_app.get("/api/config/schema", headers={"Authorization": "Bearer expired"})
    assert (bearer.status_code, bearer.json()["reason"]) == (401, "invalid_or_expired_session")
    dead = gated_app.get("/api/config/schema", headers={"Cookie": f"__Host-{SESSION_AT_COOKIE}=expired"})
    assert (dead.status_code, dead.json()["reason"]) == (401, "invalid_or_expired_session")
    assert any(SESSION_AT_COOKIE in value and "Max-Age=0" in value for value in dead.headers.get_list("set-cookie"))


def test_config_schema_hides_memory_plugins_installed_before_start_from_signed_out_callers():
    """The built-in schema is built on import, so a memory plugin already on disk when the server
    starts must not be frozen into it. Needs a fresh process: this one has imported it already."""
    from hermes_constants import get_hermes_home
    plugin = get_hermes_home() / "plugins" / "mycompany-memory"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text('"""register_memory_provider"""\n', encoding="utf-8")
    script = """
import json
from fastapi.testclient import TestClient
from hermes_cli import web_server
client = TestClient(web_server.app, base_url="http://127.0.0.1")
def options(headers):
    response = client.get("/api/config/schema", headers=headers)
    return response.json()["fields"]["memory.provider"]["options"]
print(json.dumps([options({}), options({web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN})]))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, encoding="utf-8",
                            env={**os.environ, "HERMES_HOME": str(get_hermes_home())}, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    signed_out, signed_in = json.loads(result.stdout.splitlines()[-1])
    assert signed_out == [""]
    assert "mycompany-memory" in signed_in


# ---------------------------------------------------------------------------
# OAuth round trip
# ---------------------------------------------------------------------------




def _complete_stub_login(client) -> None:
    """Walk the stub OAuth round trip so ``client`` carries a valid session.

    TestClient persists Set-Cookie across calls, so after this returns the
    client's cookie jar holds ``hermes_session_at`` / ``hermes_session_rt``
    and subsequent gated requests authenticate.
    """
    r1 = client.get("/auth/login?provider=stub", follow_redirects=False)
    assert r1.status_code == 302
    state = r1.headers["location"].split("state=")[1]
    r2 = client.get(
        f"/auth/callback?code=stub_code&state={state}",
        follow_redirects=False,
    )
    assert r2.status_code == 302


def test_gated_require_token_endpoint_accepts_cookie_session(gated_app):
    """Regression: ``_require_token`` endpoints must work under the OAuth gate.

    In gated mode the legacy ``_SESSION_TOKEN`` is NOT injected into the SPA
    (it authenticates with the session cookie). Endpoints that call
    ``_require_token`` directly — plugin install/enable/disable,
    ``/api/dashboard/plugins/hub``, and others — used to re-check the absent
    token and 401 every cookie-authenticated request, making them permanently
    unreachable behind the gate (the dashboard surfaced a
    ``401: {"detail":"Unauthorized"}`` popup on plugin install). The fix makes
    ``_require_token`` defer to the gate, which has already verified the cookie
    and attached ``request.state.session`` before the handler runs.

    We POST a deliberately invalid plugin identifier: a passing auth layer
    lets the request reach the handler, which rejects the identifier with a
    400. The assertion is simply "not 401" — proving auth succeeded without
    coupling to the validation message.
    """
    _complete_stub_login(gated_app)
    r = gated_app.post(
        "/api/dashboard/agent-plugins/install",
        headers={"Origin": "https://fly-app.fly.dev"},
        json={"identifier": "definitely not a valid identifier",
              "force": False, "enable": False},
    )
    assert r.status_code != 401, (
        "A _require_token endpoint 401'd a cookie-authenticated request under "
        f"the OAuth gate (the install-popup bug). Body: {r.text}"
    )
    # And specifically: it reached the handler's own validation.
    assert r.status_code == 400, (
        f"Expected the install handler's 400 (bad identifier), got "
        f"{r.status_code}: {r.text}"
    )


def _proxied_gate(monkeypatch, surface: str | None) -> TestClient:
    """Gated all-interfaces bind reached through a proxy that is not in ``trusted_proxies``, with
    no ``public_url``: the server sees ``http://127.0.0.1:9119`` whatever URL the browser addressed.
    *surface* is the app's ``ui_surface`` (``None``: the standalone dashboard, as on main)."""
    monkeypatch.delenv("HERMES_DASHBOARD_PUBLIC_URL", raising=False)
    clear_providers()
    register_provider(StubAuthProvider())
    for key, value in (("bound_host", "0.0.0.0"), ("bound_port", 9119), ("auth_required", True),
                       ("trusted_public_hosts", frozenset())):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    for key in ("ui_surface", "listener_public_url", "webapp_home"):
        if hasattr(web_server.app.state, key):
            monkeypatch.delattr(web_server.app.state, key)
    if surface is not None:
        monkeypatch.setattr(web_server.app.state, "ui_surface", surface, raising=False)
        monkeypatch.setattr(web_server.app.state, "listener_public_url", "", raising=False)
    return TestClient(web_server.app, base_url="http://127.0.0.1:9119")


@pytest.fixture
def proxied_gated_webapp(monkeypatch):
    """The gateway's Webapp behind the sign-in gate, reached through such a proxy."""
    yield _proxied_gate(monkeypatch, "webapp")
    clear_providers()


@pytest.fixture
def proxied_gated_dashboard(monkeypatch):
    """The standalone ``hermes dashboard`` behind the sign-in gate, reached through such a proxy."""
    yield _proxied_gate(monkeypatch, None)
    clear_providers()


def test_webapp_cookie_write_trusts_the_browsers_same_origin_verdict_behind_a_proxy(
        proxied_gated_webapp):
    """The server's own URL cannot name the browser-facing origin behind such a proxy, so
    the browser's unforgeable ``Sec-Fetch-Site`` decides: the Webapp's own page may write
    with its cookie session, a sibling or foreign page may not."""
    _complete_stub_login(proxied_gated_webapp)

    own_page = proxied_gated_webapp.post("/api/auth/ws-ticket", headers={
        "Origin": "https://dash.example.com", "Sec-Fetch-Site": "same-origin"})
    assert own_page.status_code == 200, own_page.text

    for origin, fetch_site in (("https://evil.example", "cross-site"),
                               ("https://blog.example.com", "same-site")):
        forged = proxied_gated_webapp.post("/api/auth/ws-ticket", headers={
            "Origin": origin, "Sec-Fetch-Site": fetch_site})
        assert forged.status_code == 403, (fetch_site, forged.text)
        # Behind a reverse proxy the fix is the public URL the Webapp's listener reads.
        assert "webapp.public_url" in forged.text and "dashboard.public_url" not in forged.text


def test_webapp_sign_out_from_another_origin_is_refused(proxied_gated_webapp):
    """On the Webapp a cookie sign-out is a cookie write like any other: a sibling page cannot
    sign the browser out."""
    _complete_stub_login(proxied_gated_webapp)

    out = proxied_gated_webapp.post("/auth/logout", headers={
        "Origin": "https://blog.example.com", "Sec-Fetch-Site": "same-site"}, follow_redirects=False)

    assert out.status_code == 403, out.text


@pytest.mark.parametrize("path", ["/api/auth/ws-ticket", "/auth/logout"])
@pytest.mark.parametrize("origin", ["http://dash.lan", "http://127.0.0.1:8080"])
def test_dashboard_cookie_write_requires_the_external_origin(proxied_gated_dashboard, path, origin):
    client = proxied_gated_dashboard
    _complete_stub_login(client)
    refused = client.post(path, headers={"Origin": origin}, follow_redirects=False)
    assert refused.status_code == 403, refused.text
    assert "dashboard.public_url" in refused.text and "X-Forwarded-Host" in refused.text
    assert client.cookies.get(SESSION_AT_COOKIE)

    headers = {"Origin": "http://dash.lan", "X-Forwarded-Host": "dash.lan, upstream"}
    accepted = client.post(path, headers=headers, follow_redirects=False)
    assert accepted.status_code == (302 if path == "/auth/logout" else 200), accepted.text


def test_dashboard_public_url_precedes_forwarded_origin_and_host(proxied_gated_dashboard, monkeypatch):
    client = proxied_gated_dashboard
    _complete_stub_login(client)
    path = "/api/auth/ws-ticket"
    direct = {"Origin": "http://127.0.0.1:9119"}
    assert client.post(path, headers=direct).status_code == 200
    proxy = {"X-Forwarded-Host": "dash.lan:8443, upstream", "X-Forwarded-Proto": "https, http"}
    forwarded = {**proxy, "Origin": "https://dash.lan:8443"}
    assert client.post(path, headers=forwarded).status_code == 200
    assert client.post(path, headers={**proxy, **direct}).status_code == 403
    assert client.post(path, headers={**proxy, "Origin": "http://dash.lan:8443"}).status_code == 403
    monkeypatch.setenv("HERMES_DASHBOARD_PUBLIC_URL", "https://public.example.com/prefix")
    assert client.post(path, headers={**forwarded, "Sec-Fetch-Site": "same-origin"}).status_code == 403
    assert client.post(path, headers={**proxy, "Origin": "https://public.example.com"}).status_code == 200


@pytest.mark.parametrize(("origin", "fetch_site"), [
    ("http://127.0.0.1:9119", "same-site"),
    ("http://127.0.0.1:8080", "same-site"),
    ("http://localhost:5173", "same-site"),
    ("https://evil.example", "cross-site"),
])
def test_dashboard_refuses_cookie_writes_the_browser_marks_as_another_pages(
        proxied_gated_dashboard, origin, fetch_site):
    """``SameSite=Lax`` still sends the session cookies from a same-site sibling (another local
    port or a sibling subdomain). The browser's own ``Sec-Fetch-Site`` verdict, which a page
    cannot set, names such a write: the dashboard refuses it, sign-out included, and keeps the
    session."""
    _complete_stub_login(proxied_gated_dashboard)
    headers = {"Origin": origin, "Sec-Fetch-Site": fetch_site}

    write = proxied_gated_dashboard.post("/api/auth/ws-ticket", headers=headers)
    assert write.status_code == 403, write.text

    out = proxied_gated_dashboard.post("/auth/logout", headers=headers, follow_redirects=False)
    assert out.status_code == 403, out.text
    assert proxied_gated_dashboard.cookies.get(SESSION_AT_COOKIE)

    own_page = proxied_gated_dashboard.post("/api/auth/ws-ticket", headers={
        "Origin": "http://127.0.0.1:9119", "Sec-Fetch-Site": "same-origin"})
    assert own_page.status_code == 200, own_page.text


def test_login_non_interactive_provider_returns_404_not_500(gated_app):
    """Regression: a token-only provider (drain) has no login flow, so
    /auth/login?provider=drain-secret must 404 (not 500 on start_login) and it
    must not appear in the /api/auth/providers bootstrap.
    """
    import secrets

    import plugins.dashboard_auth.drain as drain_plugin

    register_provider(
        drain_plugin.DrainSecretProvider(secret=secrets.token_urlsafe(48))
    )

    r = gated_app.get(
        "/auth/login?provider=drain-secret&next=%2F", follow_redirects=False
    )
    assert r.status_code == 404, (
        f"drain-secret login should 404, not 500: {r.status_code} {r.text}"
    )

    bootstrap = gated_app.get("/api/auth/providers")
    assert bootstrap.status_code == 200
    names = {p["name"] for p in bootstrap.json()["providers"]}
    assert "drain-secret" not in names
    assert "stub" in names


def test_callback_invalid_code_returns_400(gated_app):
    r1 = gated_app.get("/auth/login?provider=stub", follow_redirects=False)
    state = r1.headers["location"].split("state=")[1]
    r2 = gated_app.get(
        f"/auth/callback?code=BAD_CODE&state={state}",
        follow_redirects=False,
    )
    assert r2.status_code == 400


# ---------------------------------------------------------------------------
# Cookie validation
# ---------------------------------------------------------------------------


def test_invalid_cookie_returns_401_on_api(gated_app):
    gated_app.cookies.set(f"__Host-{SESSION_AT_COOKIE}", "garbage-not-a-real-token")
    r = gated_app.get("/api/sessions")
    assert r.status_code == 401


def test_bearer_401_audits_client_facing_reason(gated_app, tmp_path):
    """A rejected app bearer is a 401 the operator can see in the audit log.

    The reason written to disk is the same reason returned to the client.
    The bearer value itself must not appear in the log.
    """
    bearer = "stale-app-bearer-do-not-log"
    response = gated_app.post(
        "/api/auth/ws-ticket",
        headers={"Authorization": f"Bearer {bearer}"},
    )
    assert response.status_code == 401
    body = response.json()
    assert body["reason"] == "invalid_or_expired_session"

    log_path = tmp_path / "hermes_test" / "logs" / "dashboard-auth.log"
    raw = log_path.read_text(encoding="utf-8")
    assert bearer not in raw
    rejected = [
        event
        for line in raw.splitlines()
        if line.strip()
        for event in [json.loads(line)]
        if event.get("event") == "session_rejected"
    ]
    assert rejected, raw
    latest = rejected[-1]
    assert latest["reason"] == body["reason"]
    assert latest["path"] == "/api/auth/ws-ticket"
    assert latest.get("ip")




# ---------------------------------------------------------------------------
# Identity probe
# ---------------------------------------------------------------------------


def test_api_auth_me_returns_session_after_login(gated_app):
    r1 = gated_app.get("/auth/login?provider=stub", follow_redirects=False)
    state = r1.headers["location"].split("state=")[1]
    gated_app.get(
        f"/auth/callback?code=stub_code&state={state}",
        follow_redirects=False,
    )
    r = gated_app.get("/api/auth/me")
    assert r.status_code == 200
    body = r.json()
    assert body["user_id"] == "stub-user-1"
    assert body["email"] == "stub@example.test"
    assert body["display_name"] == "Stub User"
    assert body["provider"] == "stub"
    assert body["org_id"] == "stub-org-1"
    assert "expires_at" in body


# ---------------------------------------------------------------------------
# Loopback-mode identity probe (GH #66223)
# ---------------------------------------------------------------------------


@pytest.fixture
def loopback_app():
    """Configure web_server.app for loopback mode (auth_required=False).

    Mirrors ``gated_app`` but flips the gate off and clears ``bound_host``
    so the host-header check doesn't reject the TestClient's requests.
    """
    clear_providers()
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.bound_host = None
    web_server.app.state.auth_required = False
    client = TestClient(web_server.app, base_url="http://127.0.0.1")
    yield client
    clear_providers()
    web_server.app.state.bound_host = prev_host
    web_server.app.state.auth_required = prev_required


def test_api_auth_me_returns_loopback_identity_with_valid_token(loopback_app):
    """Regression for GH #66223.

    In loopback mode there is no OAuth ``Session``, but the legacy
    ``auth_middleware`` has already validated the ephemeral
    ``_SESSION_TOKEN``.  The handler must return a minimal identity so
    the SPA can resolve its boot state instead of spinning on a 401.
    """
    token = web_server._SESSION_TOKEN
    r = loopback_app.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200, (
        f"Expected 200 with a valid token in loopback mode, "
        f"got {r.status_code}: {r.text}"
    )
    body = r.json()
    assert body["provider"] == "loopback"
    assert body["user_id"] == "local"
    assert "display_name" in body
    assert "email" in body
    assert "org_id" in body
    assert "expires_at" in body


def test_api_auth_me_still_rejects_missing_token_in_loopback(loopback_app):
    """Security boundary (GH #66223): without a valid token the endpoint
    must still 401 even in loopback mode."""
    r = loopback_app.get("/api/auth/me")
    assert r.status_code == 401


# ---------------------------------------------------------------------------
# Zero-providers fail-closed
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Multi-provider verify: a ProviderError from one provider must not abort the
# chain when another provider can verify the token.
# ---------------------------------------------------------------------------


class _UnreachableProvider(StubAuthProvider):
    """A provider whose IDP is unreachable: verify_session always raises.

    Models the real-world bug — a self-hosted-OIDC session hits the ``nous``
    provider first, which tries to reach Nous Portal's JWKS; if that's
    unreachable ``nous`` raises ProviderError. The gate must keep trying the
    remaining providers rather than 503-ing the whole request.
    """

    name = "unreachable"
    display_name = "Unreachable IdP (test only)"

    def verify_session(self, *, access_token: str):
        from hermes_cli.dashboard_auth.base import ProviderError

        raise ProviderError("simulated: IDP/JWKS unreachable")

    def refresh_session(self, *, refresh_token: str):
        from hermes_cli.dashboard_auth.base import ProviderError

        raise ProviderError("simulated: IDP/JWKS unreachable")


def _mint_stub_at(stub: StubAuthProvider) -> str:
    """Mint a valid access-token cookie value from a StubAuthProvider via its
    own login round trip (so the HMAC signature matches what verify expects)."""
    ls = stub.start_login(redirect_uri="https://fly-app.fly.dev/auth/callback")
    state = dict(
        seg.split("=", 1)
        for seg in ls.cookie_payload["hermes_session_pkce"].split(";")
        if "=" in seg
    )["state"]
    verifier = dict(
        seg.split("=", 1)
        for seg in ls.cookie_payload["hermes_session_pkce"].split(";")
        if "=" in seg
    )["verifier"]
    session = stub.complete_login(
        code="stub_code",
        state=state,
        code_verifier=verifier,
        redirect_uri="https://fly-app.fly.dev/auth/callback",
    )
    return session.access_token


@pytest.fixture
def _gated_state():
    """Bare gated app-state setup WITHOUT registering any provider, so each
    test controls provider registration order itself. Yields a factory that
    builds the TestClient after providers are registered."""
    clear_providers()
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.bound_host = "fly-app.fly.dev"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True

    def _client() -> TestClient:
        return TestClient(web_server.app, base_url="https://fly-app.fly.dev")

    yield _client
    clear_providers()
    web_server.app.state.bound_host = prev_host
    web_server.app.state.bound_port = prev_port
    web_server.app.state.auth_required = prev_required




def test_all_providers_unreachable_returns_503(_gated_state):
    """If NO provider can verify the token AND at least one was unreachable,
    surface 503 (transient outage) rather than forcing a needless re-login."""
    register_provider(_UnreachableProvider())
    client = _gated_state()
    # Any non-empty cookie — the unreachable provider raises before parsing.
    client.cookies.set(f"__Host-{SESSION_AT_COOKIE}", "some-opaque-token")
    r = client.get("/api/auth/me")
    assert r.status_code == 503
    assert "unreachable" in r.text.lower()
