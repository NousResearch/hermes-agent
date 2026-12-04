"""HSTS on the dashboard's served ASGI app.

The dashboard emits ``Strict-Transport-Security`` only when the already-resolved ASGI scheme is
``https``. These tests drive the app uvicorn is actually given (``_build_uvicorn_server``), so the
outermost wrapper is part of what is exercised, including redirects and unhandled-error responses.
"""

import pytest

pytest.importorskip("fastapi")


@pytest.fixture(autouse=True)
def _hermetic_home(_isolate_hermes_home):
    """The state DB lives under the test HERMES_HOME."""


def _served_dashboard_app(monkeypatch):
    """The ASGI app uvicorn actually serves for the dashboard, outermost wrapper included."""
    from hermes_cli import web_server

    if not hasattr(web_server.app.state, "auth_required"):  # set by start_server at launch
        monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    config, _server = web_server._build_uvicorn_server("127.0.0.1", 0)
    return config.app


def test_http_health_omits_hsts_header(monkeypatch):
    from starlette.testclient import TestClient
    from hermes_cli import web_server

    response = TestClient(
        _served_dashboard_app(monkeypatch),
        base_url="http://testserver",
    ).get("/api/health")

    assert response.status_code == 200
    assert "strict-transport-security" not in response.headers

def test_https_health_includes_hsts_header(monkeypatch):
    from starlette.testclient import TestClient
    from hermes_cli import web_server

    response = TestClient(
        _served_dashboard_app(monkeypatch),
        base_url="https://testserver",
    ).get("/api/health")

    assert response.status_code == 200
    assert response.headers["strict-transport-security"] == "max-age=86400"

def test_https_unauthenticated_redirect_includes_hsts_header(monkeypatch):
    from starlette.testclient import TestClient
    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "auth_required", True, raising=False)
    response = TestClient(
        _served_dashboard_app(monkeypatch),
        base_url="https://testserver",
        follow_redirects=False,
    ).get("/")

    assert response.status_code == 302
    assert response.headers["strict-transport-security"] == "max-age=86400"

def test_https_unhandled_error_includes_hsts_header(monkeypatch):
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from hermes_cli import web_server

    async def raise_error(_request):
        raise RuntimeError("hsts regression")

    route = Route("/__hsts_unhandled_error", raise_error)
    web_server.app.router.routes.insert(0, route)
    try:
        response = TestClient(
            _served_dashboard_app(monkeypatch),
            base_url="https://testserver",
            raise_server_exceptions=False,
        ).get("/__hsts_unhandled_error")
    finally:
        web_server.app.router.routes.remove(route)

    assert response.status_code == 500
    assert response.headers["strict-transport-security"] == "max-age=86400"

def test_https_preserves_existing_hsts_header(monkeypatch):
    from starlette.responses import Response
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from hermes_cli import web_server

    existing_value = "max-age=31536000; includeSubDomains"

    async def existing_hsts(_request):
        return Response(
            "ok",
            headers={"Strict-Transport-Security": existing_value},
        )

    route = Route("/__hsts_existing", existing_hsts)
    web_server.app.router.routes.insert(0, route)
    try:
        response = TestClient(
            _served_dashboard_app(monkeypatch),
            base_url="https://testserver",
        ).get("/__hsts_existing")
    finally:
        web_server.app.router.routes.remove(route)

    assert response.status_code == 200
    assert response.headers["strict-transport-security"] == existing_value
