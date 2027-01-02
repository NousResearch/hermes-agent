"""The Webapp's notification worker answers without a session, like the page icons.

The browser fetches ``/notification-worker.js`` to register the worker and again for each update
check, which a notification click can start long after the sign-in expired. Behind the gate, a gated
worker script answers that check with the sign-in redirect: the update fails, and the redirect starts
an auto-SSO ``login_start`` with no sign-in behind it.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

WORKER = b"self.addEventListener('notificationclick', () => {})\n"


@pytest.fixture
def gated_webapp(monkeypatch, tmp_path):
    """The gateway's Webapp behind the sign-in gate, serving a renderer dist with the worker."""
    dist = tmp_path / "dist-webapp"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>Hermes</title>", encoding="utf-8")
    (dist / "notification-worker.js").write_bytes(WORKER)
    clear_providers()
    register_provider(StubAuthProvider())
    for key, value in (("bound_host", "0.0.0.0"), ("bound_port", 9119), ("auth_required", True),
                       ("trusted_public_hosts", frozenset()), ("ui_surface", "webapp"),
                       ("listener_public_url", ""), ("web_dist", dist)):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    yield TestClient(web_server.app, base_url="http://127.0.0.1:9119")
    clear_providers()


@pytest.mark.parametrize("prefix", [None, "/hermes"])
def test_worker_script_answers_without_a_session(gated_webapp, prefix):
    """Also behind a path-prefix proxy, which strips its prefix before the request arrives."""
    headers = {"X-Forwarded-Prefix": prefix} if prefix else {}

    response = gated_webapp.get("/notification-worker.js", headers=headers, follow_redirects=False)

    assert response.status_code == 200, response.headers.get("location")
    assert response.content == WORKER
    # A service worker registers only from a script served with a JavaScript MIME type.
    assert response.headers["content-type"].split(";")[0] == "text/javascript"
    # Reverse proxies and HTTP caches must never serve a stale service worker across updates.
    assert "no-store" in response.headers.get("cache-control", "")


@pytest.mark.parametrize("path", ["/notification-worker.js.map", "/notification-worker.jsx", "/sw.js"])
def test_other_scripts_still_require_sign_in(gated_webapp, path):
    response = gated_webapp.get(path, follow_redirects=False)

    assert response.status_code == 302
    assert "/login" in response.headers["location"]


def test_missing_worker_is_a_404_not_the_page(gated_webapp):
    (web_server.app.state.web_dist / "notification-worker.js").unlink()

    response = gated_webapp.get("/notification-worker.js", follow_redirects=False)

    assert response.status_code == 404
    assert "html" not in response.headers.get("content-type", "")


@pytest.mark.parametrize("index_alias", [False, True])
def test_worker_linked_outside_the_dist_is_a_404(gated_webapp, tmp_path, index_alias):
    dist = web_server.app.state.web_dist
    outside = tmp_path / "outside.js"
    if index_alias:
        outside.hardlink_to(dist / "index.html")
    else:
        outside.write_bytes(b"console.log('outside')\n")
    worker = dist / "notification-worker.js"
    worker.unlink()
    worker.symlink_to(outside)

    response = gated_webapp.get("/notification-worker.js", follow_redirects=False)

    assert response.status_code == 404
    assert b"outside" not in response.content
    assert "html" not in response.headers.get("content-type", "")


@pytest.mark.parametrize("path", ["/", "/index.html"])
def test_webapp_index_stays_no_store_across_updates(monkeypatch, tmp_path, path):
    """store/new-version.ts polls the Webapp index with cache: no-store to detect rebuilt entries."""
    from fastapi import FastAPI
    from hermes_cli.web_server_dashboard import mount_spa

    dist = tmp_path / "dist-webapp"
    dist.mkdir()
    index = dist / "index.html"
    index.write_text(
        '<!doctype html><html><head><script type="module" src="/assets/index-old.js"></script></head></html>',
        encoding="utf-8",
    )
    app = FastAPI()
    app.state.ui_surface = "webapp"
    app.state.auth_required = False
    app.state.web_dist = dist
    monkeypatch.setattr(web_server, "app", app)
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    mount_spa(app)
    client = TestClient(app)

    before = client.get(path)
    assert before.status_code == 200
    assert "no-store" in before.headers.get("cache-control", "")
    assert "/assets/index-old.js" in before.text

    index.write_text(
        '<!doctype html><html><head><script type="module" src="/assets/index-new.js"></script></head></html>',
        encoding="utf-8",
    )
    after = client.get(path)
    assert after.status_code == 200
    assert "no-store" in after.headers.get("cache-control", "")
    assert "/assets/index-new.js" in after.text
    assert "/assets/index-old.js" not in after.text
