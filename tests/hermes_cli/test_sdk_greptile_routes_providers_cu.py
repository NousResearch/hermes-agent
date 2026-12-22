"""Plugin routes on a running API server, provider package identity, and in-process computer-use drivers."""

import asyncio
import os
import sys

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer, unused_port

import hermes_yaml as yaml
import providers
from gateway.config import PlatformConfig
from gateway.platform_adapter import RouteRequest, RouteResponse
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.plugin import ApiRoute, install_plugin_route_dispatcher
from hermes_cli import plugins
from plugins.computer_use import load_computer_use_provider
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_KEY = "k" * 40
_AUTH = {"Authorization": f"Bearer {_KEY}"}

_ROUTES = """
from hermes_sdk import Plugin
from hermes_sdk.platform import RouteResponse

plugin = Plugin()

@plugin.http_route("GET", "/{path}")
def answer(services, request):
    return RouteResponse(200, "{reply}:" + str(sorted(request.params.items())))
"""


def _source(path: str, reply: str) -> str:
    return _ROUTES.replace("{path}", path).replace("{reply}", reply)


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_running_api_server_follows_plugin_installs_updates_and_removals(tmp_path, monkeypatch, isolation):
    home = _home_with_plugins(tmp_path, monkeypatch, {"other": "from hermes_sdk import Plugin\nplugin = Plugin()\n"},
                              isolation=isolation)
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    port = unused_port()
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": _KEY, "host": "127.0.0.1", "port": port}))
    folder = home / "plugins" / "late"

    def install(source: str) -> None:
        folder.mkdir(exist_ok=True)
        (folder / "plugin.yaml").write_text("name: late\nversion: '1.0'\n", encoding="utf-8")
        (folder / "__init__.py").write_text(source, encoding="utf-8")

    def reload(*enabled: str) -> None:
        (home / "config.yaml").write_text(
            yaml.safe_dump({"plugins": {"enabled": list(enabled), "isolation": isolation}}), encoding="utf-8")
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        api.rewire_plugin_handlers()

    async def exercise() -> None:
        assert await api.connect()
        try:
            async with ClientSession(f"http://127.0.0.1:{port}", headers=_AUTH) as client:

                async def get(path: str) -> tuple[int, str]:
                    async with client.get(f"/plugins/late/{path}") as response:
                        return response.status, await response.text()

                assert (await get("items/a"))[0] == 404
                install(_source("items/{name}", "first"))
                reload("other", "late")
                assert await get("items/a%20b") == (200, "first:[('name', 'a b')]")
                install(_source("items/{name}", "second, updated"))
                reload("other", "late")
                assert await get("items/a") == (200, "second, updated:[('name', 'a')]")
                reload("other", "late")
                assert await get("items/a") == (200, "second, updated:[('name', 'a')]")
                install(_source("moved", "third"))
                reload("other", "late")
                assert await get("moved") == (200, "third:[]")
                assert (await get("items/a"))[0] == 404
                reload("other")
                assert (await get("moved"))[0] == 404
        finally:
            await api.disconnect()

    try:
        asyncio.run(exercise())
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _route(method: str, path: str, text: str) -> ApiRoute:
    async def handle(request: RouteRequest) -> RouteResponse:
        return RouteResponse(200, f"{text}:{request.body.decode()}")

    return ApiRoute("kit", method, path, handle)


def test_dispatcher_checks_the_key_first_and_keeps_built_in_routes():
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": _KEY}))
    app = web.Application()

    async def built_in(_request: web.Request) -> web.Response:
        return web.Response(text="built in")

    async def exercise() -> None:
        dispatcher = install_plugin_route_dispatcher(app, api)
        app.router.add_get("/plugins/status", built_in)
        async with TestClient(TestServer(app)) as client:
            assert app.frozen and install_plugin_route_dispatcher(app, api) is dispatcher
            _route("POST", "/x", "post")(app, api)
            _route("PUT", "/x", "put")(app, api)
            for path in ("/plugins/kit/x", "/plugins/kit/missing"):
                assert (await client.post(path)).status == 401
            for method in ("POST", "PUT"):
                reply = await client.request(method, "/plugins/kit/x", data=b"hi", headers=_AUTH)
                assert (reply.status, await reply.text()) == (200, f"{method.lower()}:hi")
            wrong = await client.get("/plugins/kit/x", headers=_AUTH)
            assert (wrong.status, wrong.headers["Allow"]) == (405, "POST,PUT")
            missing = await client.get("/plugins/kit/missing", headers=_AUTH)
            assert missing.status == 404 and "error" in await missing.json()
            with pytest.raises(ValueError):
                _route("GET", "/{broken", "broken")(app, api)
            assert (await client.post("/plugins/kit/x", headers=_AUTH)).status == 200
            assert await (await client.get("/plugins/status")).text() == "built in"

    asyncio.run(exercise())


def test_retired_routes_leave_method_negotiation_without_another_mount():
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": _KEY}))
    app = web.Application()
    post, put = _route("POST", "/x", "post"), _route("PUT", "/x", "put")

    async def exercise() -> None:
        post(app, api)
        put(app, api)
        async with TestClient(TestServer(app), headers=_AUTH) as client:

            async def answer(method: str) -> tuple[int, str | None]:
                async with client.request(method, "/plugins/kit/x") as response:
                    return response.status, response.headers.get("Allow")

            assert await answer("GET") == (405, "POST,PUT")
            post.retire()
            assert await answer("GET") == (405, "PUT")
            assert await answer("PUT") == (200, None)
            put.retire()
            assert await answer("GET") == await answer("PUT") == (404, None)

    asyncio.run(exercise())


_PROVIDER = """
from providers import register_provider
from providers.base import ProviderProfile
register_provider(ProviderProfile(name="{name}", base_url="https://{name}.invalid"))
"""


def test_provider_packages_with_similar_names_all_stay_registered(tmp_path, monkeypatch):
    labels = ("kit/route", "kit__route", "kit-route", "kit_route", "kit.route")
    names = {providers._user_module_name(label, "home") for label in labels}
    assert len(names) == len(labels) and all(name.isidentifier() for name in names)
    assert providers._user_module_name("kit/route", "home") in names
    assert providers._user_module_name("kit/route", "elsewhere") not in names

    root = tmp_path / "plugins"
    packages = {root / "kit" / "route": "companion"}
    packages |= {root / folder: f"flat{index}" for index, folder in enumerate(labels[1:])}
    for folder, name in packages.items():
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(f"name: {name}\nkind: model-provider\n", encoding="utf-8")
        (folder / "__init__.py").write_text(_PROVIDER.format(name=name), encoding="utf-8")
    (root / "kit" / "plugin.yaml").write_text(
        "name: kit\nversion: 1.0.0\nprovides_model_providers: [route]\n", encoding="utf-8")
    (root / "kit" / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = tmp_path / "config.yaml"
    with isolated_provider_registry():
        config.write_text("plugins:\n  enabled: [kit]\n", encoding="utf-8")
        assert [name for name in packages.values() if providers.get_provider_profile(name) is None] == []
        config.write_text("plugins:\n  enabled: []\n", encoding="utf-8")
        providers.refresh_bound_home()
        assert [name for name in packages.values() if providers.get_provider_profile(name) is None] == ["companion"]


_DRIVER = """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import ComputerUseProvider

class Driver(ComputerUseProvider):
    name = "desk"
    pid = os.getpid()
    def create_backend(self, *, permission_mode):
        raise AssertionError("not needed")

plugin = Plugin()
plugin.provider(Driver())
"""


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_user_computer_use_driver_loads_in_process_only(tmp_path, monkeypatch, caplog, isolation):
    _home_with_plugins(tmp_path, monkeypatch, {"desk": _DRIVER}, isolation=isolation)
    try:
        driver = load_computer_use_provider("desk")
        if isolation == "in_process":
            assert driver is not None and driver.name == "desk" and vars(type(driver))["pid"] == os.getpid()
        else:
            assert driver is None and "plugins.isolation" in caplog.text
            assert plugins.get_plugin_manager()._running_plugin_host() is None
            assert not [name for name in sys.modules
                        if name.startswith("_hermes_user_computer_use.") and name.endswith(".desk")]
        assert load_computer_use_provider("cua") is not None
    finally:
        for name in [name for name in sys.modules if name.startswith("_hermes_user_computer_use.")]:
            del sys.modules[name]
