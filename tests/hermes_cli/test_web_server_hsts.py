"""``dashboard.hsts``: the opt-in ``Strict-Transport-Security`` header of the dashboard and the Webapp listener.

The header is off unless ``dashboard.hsts`` is true, and then goes only on a request that arrived over
HTTPS as a trusted proxy reported it. These tests drive the app uvicorn serves, with uvicorn's own
proxy-header handling in front of it, so who may say "this was HTTPS" is part of what is exercised.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.testclient import TestClient

from hermes_cli import config as hermes_config
from hermes_cli import web_server
from hermes_cli.web_server_lifecycle import build_listener_server

HSTS = "strict-transport-security"
PROXY = ("127.0.0.1", 50000)  # loopback is always a trusted proxy
STRANGER = ("203.0.113.9", 50000)
VIA_HTTPS = {"X-Forwarded-Proto": "https"}


async def _raises(_request):
    raise RuntimeError("unhandled")


def _plain_app() -> Starlette:
    """A stand-in for what a listener serves: a page, a redirect, an error and a page with its own header."""
    return Starlette(routes=[
        Route("/", lambda _r: PlainTextResponse("ok")),
        Route("/moved", lambda _r: RedirectResponse("/")),
        Route("/boom", _raises),
        Route("/own", lambda _r: Response("ok", headers={"Strict-Transport-Security": "max-age=31536000"})),
    ])


@pytest.fixture
def dashboard_setting(monkeypatch):
    """Set the ``dashboard`` section the listeners read at start."""
    def set_to(**dashboard) -> None:
        monkeypatch.setattr(hermes_config, "load_config", lambda: {"dashboard": dashboard})
        monkeypatch.setattr(web_server, "load_config", lambda: {"dashboard": dashboard})

    return set_to


def _webapp(*, auth_required: bool = True) -> object:
    """The Webapp listener's served app (``build_listener_server``), behind uvicorn's proxy handling."""
    config, _server = build_listener_server(_plain_app(), "127.0.0.1", 0, auth_required=auth_required, lifespan="off")
    config.load()
    return config.loaded_app


def _get(app, path: str = "/", *, peer=PROXY, headers=VIA_HTTPS):
    with TestClient(app, client=peer, raise_server_exceptions=False, follow_redirects=False) as client:
        return client.get(path, headers=headers)


def test_off_by_default(dashboard_setting):
    dashboard_setting()

    assert HSTS not in _get(_webapp()).headers


@pytest.mark.parametrize("dashboard", [{}, {"hsts": False}, {"hsts": "true"}])
def test_off_serves_the_very_same_app(dashboard_setting, monkeypatch, dashboard):
    """Nothing is put in front of either listener's app unless the setting is on."""
    dashboard_setting(**dashboard)
    monkeypatch.setattr(web_server.app.state, "auth_required", True, raising=False)
    served = _plain_app()

    assert build_listener_server(served, "127.0.0.1", 0, auth_required=True, lifespan="off")[0].app is served
    assert web_server._build_uvicorn_server("127.0.0.1", 0)[0].app is web_server.app


@pytest.mark.parametrize("value", [False, None, "true", 1, "yes"])
def test_only_true_turns_it_on(dashboard_setting, value):
    dashboard_setting(hsts=value)

    assert HSTS not in _get(_webapp()).headers


@pytest.mark.parametrize(("path", "status"), [("/", 200), ("/moved", 307), ("/boom", 500)])
def test_on_for_https_from_a_trusted_proxy(dashboard_setting, path, status):
    """Pages, redirects and the response built for an unhandled error all carry it."""
    dashboard_setting(hsts=True)

    response = _get(_webapp(), path)

    assert response.status_code == status
    assert response.headers[HSTS] == "max-age=86400"


def test_never_over_plain_http(dashboard_setting):
    dashboard_setting(hsts=True)

    assert HSTS not in _get(_webapp(), headers={}).headers
    assert HSTS not in _get(_webapp(), headers={"X-Forwarded-Proto": "http"}).headers


def test_a_peer_that_is_no_trusted_proxy_cannot_claim_https(dashboard_setting):
    dashboard_setting(hsts=True)

    assert HSTS not in _get(_webapp(), peer=STRANGER).headers


def test_a_configured_proxy_can(dashboard_setting):
    dashboard_setting(hsts=True, trusted_proxies=[STRANGER[0]])

    assert _get(_webapp(), peer=STRANGER).headers[HSTS] == "max-age=86400"


def test_a_listener_without_the_sign_in_gate_reads_no_forwarded_scheme(dashboard_setting):
    """A loopback-only listener takes no proxy headers at all, so it never sees HTTPS."""
    dashboard_setting(hsts=True)

    assert HSTS not in _get(_webapp(auth_required=False)).headers


def test_a_value_the_app_set_is_kept(dashboard_setting):
    dashboard_setting(hsts=True)

    assert _get(_webapp(), "/own").headers.get_list(HSTS) == ["max-age=31536000"]


@pytest.mark.parametrize(("enabled", "expected"), [(True, "max-age=86400"), (False, None)])
def test_the_dashboard_listener_follows_the_same_setting(dashboard_setting, monkeypatch, enabled, expected):
    """``hermes dashboard`` builds its own server: its health answer carries the header."""
    dashboard_setting(hsts=enabled)
    monkeypatch.setattr(web_server.app.state, "auth_required", True, raising=False)
    config, _server = web_server._build_uvicorn_server("127.0.0.1", 0)
    config.load()

    with TestClient(config.loaded_app, client=PROXY, follow_redirects=False) as client:
        response = client.get("/api/health", headers=VIA_HTTPS)

    assert response.status_code == 200, response.text
    assert response.headers.get(HSTS) == expected


def test_the_running_gateway_listener_sends_it(tmp_path, monkeypatch):
    """The gateway puts its own layer around the loaded listener at start. The header still follows the
    scheme uvicorn resolved behind that layer, so a request the proxy reported as HTTPS carries it."""
    from gateway import run_api

    class Mount:
        """The dashboard mount, serving the stand-in app."""

        def __init__(self, _runner, state):
            self.state, self._app = state, _plain_app()

        async def ensure(self):
            pass

        async def close(self):
            pass

        async def __call__(self, scope, receive, send):
            await self._app(scope, receive, send)

    (tmp_path / "config.yaml").write_text(
        "dashboard:\n  hsts: true\n  public_url: https://hermes.example\n", encoding="utf-8")  # the gate is on
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(run_api, "GatewayDashboardMount", Mount)
    runner = SimpleNamespace(_draining=False, session_runtime_descriptor={"state": "ready"})

    async def answers():
        handle = await run_api.start_gateway_api(runner)
        try:
            async with httpx.AsyncClient(base_url=handle.api_origin, trust_env=False) as client:
                return await client.get("/", headers=VIA_HTTPS), await client.get("/")
        finally:
            await run_api.stop_gateway_api(handle)

    https, plain = asyncio.run(answers())

    assert (https.status_code, https.headers.get_list(HSTS)) == (200, ["max-age=86400"])
    assert plain.status_code == 200 and HSTS not in plain.headers
