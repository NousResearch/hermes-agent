"""Gateway startup and Webapp listener ignore inherited HERMES_SERVE_HEADLESS (#158262).

``hermes serve`` exports ``HERMES_SERVE_HEADLESS=1`` in its own process so ``mount_spa()``
disables the browser SPA. A gateway started from any descendant shell must never inherit that
mode: ``start_gateway`` drops the flag before config/listener/dashboard load, ``GatewayDashboardMount``
never imports the dashboard in headless mode, and ``mount_spa()`` never disables a Webapp surface,
while standalone ``hermes serve`` stays headless.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]

_WEBAPP_MOUNT_PROBE = r"""
import asyncio, json, os, sys, types
from pathlib import Path

repo, home, dist = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo))

import httpx
from gateway.run_api import start_gateway_api, stop_gateway_api
from gateway.webapp_listener import WebappMount


async def main():
    runner = types.SimpleNamespace(session_runtime_descriptor=None, session_authority=None)
    handle = await start_gateway_api(
        runner, host="127.0.0.1", port=0, webapp=WebappMount(dist=dist, home=home, public_url="")
    )
    try:
        async with httpx.AsyncClient(base_url=handle.api_origin, trust_env=False) as client:
            root = await client.get("/")
            sessions = await client.get("/sessions")
            result = {
                "root_status": root.status_code,
                "root_body": root.text,
                "sessions_status": sessions.status_code,
                "sessions_body": sessions.text,
                "env_after": os.environ.get("HERMES_SERVE_HEADLESS"),
            }
    finally:
        await stop_gateway_api(handle)
    print(json.dumps(result))


asyncio.run(main())
"""


def test_start_gateway_drops_inherited_serve_headless_before_boot(monkeypatch):
    """start_gateway settles its own process env before config/listener/dashboard load."""
    from gateway import run_bootstrap
    from hermes_cli import update_proxy_env

    class _StopAfterEnv(BaseException):
        pass

    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")
    monkeypatch.setenv("HERMES_UNRELATED_SENTINEL", "keep-me")
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    monkeypatch.setattr(run_bootstrap, "_refuse_profile_run_elsewhere", lambda: None)
    monkeypatch.setattr(update_proxy_env, "restore_user_proxy_env", lambda: (_ for _ in ()).throw(_StopAfterEnv()))

    with pytest.raises(_StopAfterEnv):
        asyncio.run(run_bootstrap.start_gateway())

    assert "HERMES_SERVE_HEADLESS" not in os.environ
    assert os.environ.get("HERMES_EXEC_ASK") == "1"
    assert os.environ.get("HERMES_UNRELATED_SENTINEL") == "keep-me"


def test_gateway_webapp_listener_serves_spa_despite_inherited_serve_headless(tmp_path):
    """Fresh process starting the gateway Webapp with HERMES_SERVE_HEADLESS=1 serves the SPA."""
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    dist = tmp_path / "dist-webapp"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><head></head><body>GatewayWebapp</body></html>", encoding="utf-8")

    env = {
        **os.environ,
        "HERMES_HOME": str(home),
        "HERMES_SERVE_HEADLESS": "1",
        "HERMES_DISABLE_LAZY_INSTALLS": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", _WEBAPP_MOUNT_PROBE, str(REPO), str(home), str(dist)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["root_status"] == 200, payload
    assert "GatewayWebapp" in payload["root_body"], payload
    assert "Headless backend" not in payload["root_body"]
    assert payload["sessions_status"] == 200, payload
    assert "GatewayWebapp" in payload["sessions_body"], payload
    assert payload["env_after"] is None


def test_mount_spa_never_disables_webapp_surface_but_keeps_standalone_serve_headless(tmp_path, monkeypatch):
    """mount_spa honors webapp surface / explicit headless=False while keeping serve headless."""
    from hermes_cli import web_server, web_server_dashboard

    dist = tmp_path / "dist-webapp"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><head></head><body>WebappSPA</body></html>", encoding="utf-8")
    monkeypatch.setattr(web_server, "WEB_DIST", dist)
    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")

    # Webapp surface must still mount the SPA even if HERMES_SERVE_HEADLESS=1 is present.
    webapp_app = FastAPI()
    webapp_app.state.ui_surface = "webapp"
    webapp_app.state.web_dist = dist
    web_server_dashboard.mount_spa(webapp_app)
    webapp_client = TestClient(webapp_app)
    resp = webapp_client.get("/sessions")
    assert resp.status_code == 200
    assert "WebappSPA" in resp.text

    # Standalone `hermes serve` (non-webapp) must remain headless.
    serve_app = FastAPI()
    serve_app.state.auth_required = True
    web_server_dashboard.mount_spa(serve_app)
    serve_client = TestClient(serve_app)
    for route in ("/", "/sessions"):
        headless_resp = serve_client.get(route)
        assert headless_resp.status_code == 404
        assert "Headless backend (hermes serve)" in headless_resp.json()["error"]
