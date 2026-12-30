"""A plugin installed and enabled after the web server imported must serve its backend API on the
first request — no restart — and stop serving once disabled.

Includes regression tests for #163818 (concurrent first requests during hot mount).
"""

import asyncio
import json
import sys
import threading

import httpx
import pytest

from hermes_cli import web_server


@pytest.fixture
def client(_isolate_hermes_home):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    original_routes = list(app.router.routes)
    original_modules = set(sys.modules)
    web_server._dashboard_plugins_cache = None
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    try:
        yield c
    finally:
        app.router.routes[:] = original_routes
        web_server._dashboard_plugins_cache = None
        for name in set(sys.modules) - original_modules:
            if name.startswith("hermes_dashboard_plugin_"):
                del sys.modules[name]


def _install_late_plugin(home, *, enabled: bool) -> None:
    dash = home / "plugins" / "late-probe" / "dashboard"
    dash.mkdir(parents=True)
    (dash / "manifest.json").write_text(json.dumps({"name": "late-probe", "api": "plugin_api.py"}))
    (dash / "plugin_api.py").write_text(
        "from fastapi import APIRouter\nrouter = APIRouter()\n"
        "@router.get('/ping')\nasync def ping():\n    return {'pong': True}\n"
    )
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg.setdefault("plugins", {})["enabled"] = ["late-probe"] if enabled else []
    save_config(cfg)


def test_plugin_enabled_after_startup_serves_without_restart(client):
    from hermes_constants import get_hermes_home

    assert client.get("/api/plugins/late-probe/ping").status_code == 404
    _install_late_plugin(get_hermes_home(), enabled=True)

    first = client.get("/api/plugins/late-probe/ping", follow_redirects=False)
    assert (first.status_code, first.json()) == (200, {"pong": True})
    assert client.get("/api/plugins/late-probe/missing").status_code == 404

    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg["plugins"]["enabled"], cfg["plugins"]["disabled"] = [], ["late-probe"]
    save_config(cfg)
    assert client.get("/api/plugins/late-probe/ping").status_code == 404


def test_installed_but_not_enabled_plugin_is_never_imported(client):
    from hermes_constants import get_hermes_home

    _install_late_plugin(get_hermes_home(), enabled=False)
    (get_hermes_home() / "plugins" / "late-probe" / "dashboard" / "plugin_api.py").write_text(
        "raise SystemExit('imported a not-enabled plugin')\n")
    assert client.get("/api/plugins/late-probe/ping").status_code == 404


def test_concurrent_first_requests_all_get_the_plugin_answer(client, monkeypatch):
    """Regression for #163818: concurrent first requests arriving while the first is still
    mounting the plugin must re-route to the newly mounted routes instead of returning 404."""
    from hermes_cli import plugin_isolation, web_server_dashboard
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    _install_late_plugin(get_hermes_home(), enabled=True)

    mounting_started = threading.Event()
    peers_entered_hot_mount = threading.Event()
    real_import = plugin_isolation.import_user_code
    real_try_hot_mount = web_server_dashboard._try_hot_mount_plugin_api
    import_count = 0
    mount_calls = 0
    counter_lock = threading.Lock()

    def gated_import(api_path, module_name):
        nonlocal import_count
        if module_name == "hermes_dashboard_plugin_late-probe":
            with counter_lock:
                import_count += 1
            mounting_started.set()
            assert peers_entered_hot_mount.wait(timeout=5.0)
        return real_import(api_path, module_name)

    def observed_hot_mount(name):
        nonlocal mount_calls
        if name == "late-probe":
            with counter_lock:
                mount_calls += 1
                if mount_calls >= 3:
                    peers_entered_hot_mount.set()
        return real_try_hot_mount(name)

    monkeypatch.setattr(plugin_isolation, "import_user_code", gated_import)
    monkeypatch.setattr(web_server_dashboard, "_try_hot_mount_plugin_api", observed_hot_mount)

    headers = {_SESSION_HEADER_NAME: _SESSION_TOKEN}

    async def run_concurrent():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            first_task = asyncio.create_task(ac.get("/api/plugins/late-probe/ping", headers=headers))
            assert await asyncio.to_thread(mounting_started.wait, 5.0)
            second_task = asyncio.create_task(ac.get("/api/plugins/late-probe/ping", headers=headers))
            third_task = asyncio.create_task(ac.get("/api/plugins/late-probe/ping", headers=headers))
            return await asyncio.gather(first_task, second_task, third_task)

    responses = asyncio.run(run_concurrent())
    for resp in responses:
        assert (resp.status_code, resp.json()) == (200, {"pong": True})
    assert import_count == 1


def test_concurrent_and_subsequent_unknown_subpaths_return_404_without_loop(client, monkeypatch):
    """Unknown subpaths on a concurrently or previously mounted plugin, and nonexistent plugins,
    must return 404 cleanly without infinite re-routing."""
    from hermes_cli import plugin_isolation, web_server_dashboard
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    _install_late_plugin(get_hermes_home(), enabled=True)

    mounting_started = threading.Event()
    second_entered_hot_mount = threading.Event()
    real_import = plugin_isolation.import_user_code
    real_try_hot_mount = web_server_dashboard._try_hot_mount_plugin_api
    mount_calls = 0
    counter_lock = threading.Lock()

    def gated_import(api_path, module_name):
        if module_name == "hermes_dashboard_plugin_late-probe":
            mounting_started.set()
            assert second_entered_hot_mount.wait(timeout=5.0)
        return real_import(api_path, module_name)

    def observed_hot_mount(name):
        nonlocal mount_calls
        if name == "late-probe":
            with counter_lock:
                mount_calls += 1
                if mount_calls >= 2:
                    second_entered_hot_mount.set()
        return real_try_hot_mount(name)

    monkeypatch.setattr(plugin_isolation, "import_user_code", gated_import)
    monkeypatch.setattr(web_server_dashboard, "_try_hot_mount_plugin_api", observed_hot_mount)

    headers = {_SESSION_HEADER_NAME: _SESSION_TOKEN}

    async def run_concurrent():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            first_task = asyncio.create_task(ac.get("/api/plugins/late-probe/ping", headers=headers))
            assert await asyncio.to_thread(mounting_started.wait, 5.0)
            miss_task = asyncio.create_task(ac.get("/api/plugins/late-probe/nonexistent", headers=headers))
            return await asyncio.gather(first_task, miss_task)

    first, concurrent_miss = asyncio.run(run_concurrent())
    assert (first.status_code, first.json()) == (200, {"pong": True})
    assert concurrent_miss.status_code == 404

    calls_before_subsequent = mount_calls
    subsequent_miss = client.get("/api/plugins/late-probe/still-missing")
    assert subsequent_miss.status_code == 404
    assert mount_calls == calls_before_subsequent + 1

    unknown_plugin = client.get("/api/plugins/nonexistent-plugin/ping")
    assert unknown_plugin.status_code == 404

