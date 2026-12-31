"""Every privileged SPA document uses the same bootstrap policy: uncached, prefixed, and tokenless
whenever the gate or the surface withholds the session token. Where the surface's policy keeps the
token out of HTML (the Webapp and the dashboard), ``/index.html`` gets that bootstrap too, so no
spelling of the entry document carries the session token."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

HTML = '<html><head><script src="/assets/app.js"></script></head><body>fixture</body></html>'


def _spa(monkeypatch, tmp_path, *, surface, gated) -> TestClient:
    from hermes_cli import web_server as server
    from hermes_cli.web_server_dashboard import mount_spa

    (tmp_path / "index.html").write_text(HTML)
    (tmp_path / "help.html").write_text("<html><body>help</body></html>")
    app = FastAPI()
    if surface is not None:
        app.state.ui_surface = surface
    app.state.auth_required = gated
    app.state.web_dist = tmp_path
    monkeypatch.setattr(server, "app", app)
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    mount_spa(app)
    return TestClient(app)


@pytest.mark.parametrize("surface", ["webapp", None], ids=["webapp", "dashboard"])
@pytest.mark.parametrize("prefix", ["", "/hermes"])
@pytest.mark.parametrize("path", ["/", "/chat/session", "/index.html", "/help.html"])
def test_spa_documents_share_the_bootstrap_policy(monkeypatch, tmp_path, surface, prefix, path):
    from hermes_cli import web_server as server

    response = _spa(monkeypatch, tmp_path, surface=surface, gated=True).get(
        path, headers={"X-Forwarded-Prefix": prefix})
    assert response.status_code == 200
    if path in ("/", "/chat/session", "/index.html"):
        # /index.html is included: every entry to the app gets the bootstrap.
        assert "no-store" in response.headers.get("cache-control", "")
        assert f'window.__HERMES_BASE_PATH__="{prefix}"' in response.text
        assert f'src="{prefix}/assets/app.js"' in response.text
    assert server._SESSION_TOKEN not in response.text


@pytest.mark.parametrize("gated", [False, True])
def test_the_dashboard_index_html_gets_the_tokenless_bootstrap(monkeypatch, tmp_path, gated):
    """Gated or not, the dashboard's ``/index.html`` is the bootstrapped page without the session
    token, and names no surface: only the Webapp's page carries ``__HERMES_UI_SURFACE__``, which
    its renderer reads."""
    from hermes_cli import web_server as server

    client = _spa(monkeypatch, tmp_path, surface=None, gated=gated)

    for path in ("/", "/index.html"):
        page = client.get(path)
        assert page.status_code == 200
        assert "no-store" in page.headers.get("cache-control", "")
        assert 'window.__HERMES_BASE_PATH__=""' in page.text
        assert server._SESSION_TOKEN not in page.text
        assert "__HERMES_SESSION_TOKEN__" not in page.text
        assert "__HERMES_UI_SURFACE__" not in page.text


def test_the_webapp_page_names_its_surface(monkeypatch, tmp_path):
    client = _spa(monkeypatch, tmp_path, surface="webapp", gated=False)

    for path in ("/", "/index.html"):
        assert 'window.__HERMES_UI_SURFACE__="webapp"' in client.get(path).text


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("path", ["/", "/chat/session", "/index.html"])
def test_no_other_origin_may_frame_the_dashboard(monkeypatch, tmp_path, gated, path):
    """A page on another port of this host is another origin of the same site, so the sign-in cookie reaches a
    frame of ours inside it. A proxy path on the dashboard's own origin keeps its frame."""
    page = _spa(monkeypatch, tmp_path, surface=None, gated=gated).get(path)

    assert page.status_code == 200
    assert page.headers["content-security-policy"] == "frame-ancestors 'self'"


def test_no_other_origin_may_frame_the_missing_bundle_page(monkeypatch, tmp_path):
    client = _spa(monkeypatch, tmp_path, surface=None, gated=False)
    (tmp_path / "index.html").unlink()

    page = client.get("/", headers={"accept": "text/html"})
    assert page.status_code == 404
    assert page.headers["content-security-policy"] == "frame-ancestors 'self'"
