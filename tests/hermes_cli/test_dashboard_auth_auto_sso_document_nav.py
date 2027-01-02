"""Auto-SSO starts on a top-level document load only (#180138 / HADESK-1499).

An expired session's browser keeps fetching subresources on its own: ``/sw.js`` for a
service-worker update, ``/manifest.webmanifest``, the hashed bundles. Those requests cannot follow
the cross-site IdP redirect, and the redirect armed the one-shot ``hermes_sso_attempt`` loop guard,
so the user's next page load fell back to ``/login`` instead of signing in silently.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth.cookies import SSO_ATTEMPT_COOKIE
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

LOGIN_PAGE = "/login"
AUTO_SSO = "/auth/login?provider=stub"

#: What a browser sends for a typed URL or a clicked link.
PAGE_LOAD = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
             "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Site": "none"}


BUNDLE = b"console.log('hermes')\n"


@pytest.fixture
def gated_app(monkeypatch, tmp_path):
    """The gate active with the one interactive stub provider, serving a dist with a bundle."""
    dist = tmp_path / "dist-webapp"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>Hermes</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_bytes(BUNDLE)
    clear_providers()
    register_provider(StubAuthProvider())
    monkeypatch.setattr(web_server.app.state, "web_dist", dist, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", "fly-app.fly.dev", raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(web_server.app.state, "auth_required", True, raising=False)
    yield TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    clear_providers()


def _sso_attempt_cookies(response) -> list[str]:
    return [c for c in response.headers.get_list("set-cookie") if SSO_ATTEMPT_COOKIE in c]


def _guard_armed(client) -> bool:
    return any(SSO_ATTEMPT_COOKIE in cookie.name for cookie in client.cookies.jar)


def test_service_worker_update_never_burns_the_page_load_guard(gated_app):
    """The worker's update check is what starts while the sign-in is expired."""
    worker = gated_app.get("/sw.js", follow_redirects=False,
                           headers={"Accept": "*/*", "Sec-Fetch-Dest": "serviceworker",
                                    "Sec-Fetch-Mode": "same-origin", "Sec-Fetch-Site": "same-origin"})

    assert worker.status_code == 302
    assert worker.headers["location"].startswith(LOGIN_PAGE)
    assert AUTO_SSO not in worker.headers["location"]
    assert _sso_attempt_cookies(worker) == []
    assert not _guard_armed(gated_app)

    # The page load that follows still gets its one silent attempt.
    page = gated_app.get("/", follow_redirects=False)
    assert page.headers["location"].startswith(AUTO_SSO)


@pytest.mark.parametrize("headers", [
    pytest.param({}, id="no-fetch-metadata"),
    pytest.param({"Accept": "*/*"}, id="wildcard-accept"),
    pytest.param({"Accept": "text/javascript"}, id="javascript-accept"),
])
def test_worker_script_is_never_a_document_load(gated_app, headers):
    """The path alone disqualifies it, whatever a browser without Fetch Metadata sends."""
    worker = gated_app.get("/sw.js", headers=headers, follow_redirects=False)

    assert worker.status_code == 302
    assert worker.headers["location"].startswith(LOGIN_PAGE)
    assert AUTO_SSO not in worker.headers["location"]
    assert _sso_attempt_cookies(worker) == []


@pytest.mark.parametrize("headers", [
    {"Accept": "text/html", "Sec-Fetch-Dest": "serviceworker"},
    {"Accept": "text/html", "Sec-Fetch-Dest": "empty"},
    {"Accept": "text/html", "Sec-Fetch-Dest": "script"},
    {"Accept": "text/html", "Sec-Fetch-Mode": "cors"},
    {"Accept": "text/html", "Sec-Fetch-Mode": "no-cors"},
    {"Accept": "text/html", "Sec-Fetch-Mode": "same-origin"},
    {"Accept": "application/json"},
    {"Accept": "text/javascript"},
])
def test_extensionless_route_with_one_non_navigation_header(gated_app, headers):
    """Each header disqualifies a path no asset suffix would catch, on its own."""
    response = gated_app.get("/sessions", headers=headers, follow_redirects=False)

    assert response.status_code == 302
    assert response.headers["location"].startswith(LOGIN_PAGE)
    assert AUTO_SSO not in response.headers["location"]
    assert _sso_attempt_cookies(response) == []


@pytest.mark.parametrize("path", ["/report.json", "/download.js"])
def test_explicit_document_verdict_beats_the_asset_suffix(gated_app, path):
    """Fetch Metadata naming a document load outranks the extension heuristic."""
    page = gated_app.get(path, headers=PAGE_LOAD, follow_redirects=False)

    assert page.status_code == 302
    assert page.headers["location"].startswith(AUTO_SSO)
    assert _sso_attempt_cookies(page) != []


@pytest.mark.parametrize("headers", [
    pytest.param({"Accept": "*/*", "Sec-Fetch-Dest": "manifest", "Sec-Fetch-Mode": "cors"},
                 id="manifest-dest"),
    pytest.param({"Accept": "application/manifest+json"}, id="manifest-accept"),
    pytest.param({}, id="no-fetch-metadata"),
])
def test_manifest_fetch_is_never_a_document_load(gated_app, headers):
    manifest = gated_app.get("/manifest.webmanifest", headers=headers, follow_redirects=False)

    assert manifest.status_code == 302
    assert manifest.headers["location"].startswith(LOGIN_PAGE)
    assert AUTO_SSO not in manifest.headers["location"]
    assert _sso_attempt_cookies(manifest) == []


@pytest.mark.parametrize("path", ["/static/app.js", "/static/app.css", "/static/app.json",
                                  "/static/chunk.js.map", "/icons/logo.svg", "/static/font.woff2"])
def test_subresource_without_fetch_metadata_is_not_a_page_load(gated_app, path):
    """A browser that sends no ``Sec-Fetch-Dest`` must still not start the bounce for an asset."""
    response = gated_app.get(path, follow_redirects=False)

    assert response.status_code == 302
    assert response.headers["location"].startswith(LOGIN_PAGE)
    assert AUTO_SSO not in response.headers["location"]
    assert _sso_attempt_cookies(response) == []


def test_asset_mount_fetch_leaves_the_next_page_load_alone(gated_app):
    """``/assets/*`` answers as a public mount; either way it must not arm the guard."""
    bundle = gated_app.get("/assets/app.js", follow_redirects=False)

    assert bundle.status_code == 200, bundle.headers.get("location")
    assert bundle.content == BUNDLE
    assert _sso_attempt_cookies(bundle) == []
    assert not _guard_armed(gated_app)

    page = gated_app.get("/", follow_redirects=False)
    assert page.headers["location"].startswith(AUTO_SSO)


@pytest.mark.parametrize("method", ["HEAD", "POST", "PUT", "DELETE", "OPTIONS"])
def test_page_load_guard_is_get_only(gated_app, method):
    """``HEAD`` is a probe, not a page load: it arms nothing for the load that follows."""
    response = gated_app.request(method, "/", headers=PAGE_LOAD,
                                 follow_redirects=False)

    assert response.status_code == 302
    assert response.headers["location"].startswith(LOGIN_PAGE)
    assert AUTO_SSO not in response.headers["location"]
    assert _sso_attempt_cookies(response) == []
    assert not _guard_armed(gated_app)


@pytest.mark.parametrize("path", ["/", "/sessions", "/analytics/models"])
def test_spa_page_loads_still_auto_redirect(gated_app, path):
    page = gated_app.get(path, headers=PAGE_LOAD, follow_redirects=False)

    assert page.status_code == 302
    assert page.headers["location"].startswith(AUTO_SSO)
    assert _sso_attempt_cookies(page) != []


@pytest.mark.parametrize("path", ["/", "/sessions"])
def test_page_load_without_fetch_metadata_still_auto_redirects(gated_app, path):
    """``TestClient`` sends ``Accept: */*`` and no Fetch Metadata, like a pre-Fetch-Metadata browser."""
    page = gated_app.get(path, follow_redirects=False)

    assert page.status_code == 302
    assert page.headers["location"].startswith(AUTO_SSO)
