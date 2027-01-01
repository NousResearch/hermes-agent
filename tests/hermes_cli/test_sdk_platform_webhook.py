"""``PlatformTraits.webhook``: Hermes opens the endpoint, the transport verifies and answers. Plugins load through
discovery in both isolation modes and requests travel over real sockets."""

import asyncio
import contextlib
import gzip
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("aiohttp")
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

import hermes_yaml as yaml
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platform_registry import platform_registry
from gateway.platforms import plugin_webhook
from gateway.platforms.shared_ingress import publish_shared_ingress
from gateway.platforms.webhook import WebhookAdapter
from hermes_cli import plugins
from hermes_cli.gateway_migrate import platform_serves_profile_prefix
from hermes_cli.plugin_sdk.platform_entry import webhook_refusal
from hermes_cli.plugins_manifest import PluginManifest
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_sdk.platform import PlatformTraits, WebhookSpec
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.waiting import async_wait_until

_SOURCE = """
import asyncio, gzip, hashlib, hmac, json, os
from hermes_constants import get_hermes_home
from hermes_sdk import Plugin
from hermes_sdk.platform import (
    ChatInfo, Inbound, Platform, PlatformTraits, Receipt, RouteResponse, WebhookRequest, WebhookSpec,
)

plugin = Plugin()


class Hook:
    def __init__(self, services):
        self.services = services

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        self.dispatch, self.report_failure = dispatch, report_failure
        return os.environ.get("HOOK_CONNECT") != "fail"

    async def disconnect(self):
        pass

    async def send(self, message):
        return Receipt(True)

    async def get_chat_info(self, chat_id):
        return ChatInfo(chat_id, "dm")

    async def webhook(self, request):
        assert type(request) is WebhookRequest
        signature = hmac.new(b"key", request.body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(request.headers.get("x-signature", ""), signature):
            return RouteResponse(401, "bad signature")
        compressed = request.headers.get("content-encoding") == "gzip"
        order = json.loads(gzip.decompress(request.body) if compressed else request.body)
        if order.get("wait"):
            reader, writer = await asyncio.open_connection("127.0.0.1", order["wait"])
            try:
                await reader.read()
            except asyncio.CancelledError:
                if not order.get("stubborn"):
                    raise
                await reader.read()
            finally:
                writer.close()
        if order.get("raise"):
            raise ValueError("private text")
        if order.get("fail"):
            await self.report_failure("gone", retryable=True)
        if "text" in order:
            await self.dispatch(Inbound("c", "u", order["text"]))
        return RouteResponse(202, json.dumps({
            "path": request.path, "remote": request.remote, "tags": request.headers.get("x-tag"),
            "home": str(get_hermes_home()), "size": len(request.body)}), "application/json")


class Plain(Hook):
    webhook = None


SPEC = WebhookSpec(host_key="hook_host", path_key="hook_path", default_path="/hook", max_body_bytes=2000)
for name, create, spec in (("hook", Hook, SPEC), ("rival", Hook, SPEC), ("legacy", Hook, None)):
    plugin.platform(Platform(
        name=name, label=name, available=lambda: True, create=create,
        seed=lambda services: {"hook_port": "0", "hook_path": "/seeded"},
        binds_port=lambda settings: settings.extra.get("mode") != "socket",
        traits=PlatformTraits(listen_port=("hook_port", 8765), webhook=spec),
    ))
"""
_SHA = "a" * 40


def _record(home, tier="verified", pin=_SHA):
    """The installer's own record of a catalog install."""
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"hook": {
        "source": "https://example.invalid/hook", "revision": _SHA, "pinned": True,
        "catalog": {"name": "hook", "repo": "https://example.invalid/hook", "tier": tier, "sha": _SHA, "pin": pin},
    }}), encoding="utf-8")


@pytest.fixture(params=["in_process", "host"])
def install(tmp_path, monkeypatch, request):
    managers = []

    def load(record=None, source=_SOURCE):
        home = _home_with_plugins(tmp_path, monkeypatch, {"hook": source}, isolation=request.param)
        (home / "plugins" / "hook" / "plugin.yaml").write_text(yaml.safe_dump(
            {"name": "hook", "version": "1.0", "kind": "platform"}), encoding="utf-8")
        if record is not None:
            _record(home, **record)
        manager = plugins.get_plugin_manager()
        managers.append(manager)
        manager.discover_and_load(force=True)
        assert (manager._running_plugin_host() is not None) == (request.param == "host")
        return manager

    yield load
    for manager in managers:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


@pytest.fixture
def hosted(install):
    assert not install({}).failed_loads()
    return plugins.get_plugin_manager()._running_plugin_host() is not None


def _adapter(name="hook", **extra):
    adapter = platform_registry.create_adapter(name, PlatformConfig(enabled=True, extra={"hook_port": 0, **extra}))
    received = []

    async def handle(event):
        received.append(event.text)

    adapter.handle_message = handle
    adapter.received = received
    return adapter


def _signed(order, **headers):
    import hashlib
    import hmac

    body = json.dumps(order).encode()
    if headers.get("Content-Encoding") == "gzip":
        body = gzip.compress(body, mtime=0)
    return {"data": body, "headers": {"X-Signature": hmac.new(b"key", body, hashlib.sha256).hexdigest(), **headers}}


@contextlib.asynccontextmanager
async def _connected(adapter, path="/hook"):
    assert await adapter.connect(), adapter.fatal_error_message
    try:
        async with ClientSession() as client:
            yield client, f"{adapter._bound_listener_base}{path}"
    finally:
        await adapter.disconnect()


@contextlib.asynccontextmanager
async def _gate():
    """A port that holds a handler sent ``{"wait": port}``, in this process or the plugin host. ``started`` is
    set once the handler is there; ``release``, also set on exit, lets it go on."""
    started, release = asyncio.Event(), asyncio.Event()

    async def hold(_reader, writer):
        started.set()
        await release.wait()
        writer.close()

    server = await asyncio.start_server(hold, "127.0.0.1", 0)
    async with server:
        try:
            yield SimpleNamespace(port=server.sockets[0].getsockname()[1], started=started, release=release)
        finally:
            release.set()


def test_the_transport_gets_plain_verified_input_on_its_own_port(hosted, tmp_path):
    async def run():
        adapter = _adapter()
        async with _connected(adapter) as (client, url):
            async with client.post(url, **_signed({"text": "hi"}, **{"X-Tag": "a"})) as reply:
                assert (reply.status, reply.content_type) == (202, "application/json")
                assert await reply.json() == {"path": "/hook", "remote": "127.0.0.1", "tags": "a",
                                              "home": str(tmp_path / ".hermes"), "size": 14}
            async with client.post(url, data=b"{}", headers={"X-Signature": "no"}) as reply:
                assert (reply.status, await reply.text()) == (401, "bad signature")
            for method, target, status in (("GET", url, 405), ("PUT", url, 405), ("POST", url + "/x", 404)):
                async with client.request(method, target) as reply:
                    assert reply.status == status
            async with client.post(url, data=b"x" * 2001) as reply:
                assert reply.status == 413

            async def chunks():
                for _ in range(3):
                    yield b"x" * 1000

            async with client.post(url, data=chunks()) as reply:
                assert reply.status == 413
        assert adapter.received == ["hi"]
        async with ClientSession() as client:
            with pytest.raises(OSError):
                await client.post(url)

    asyncio.run(run())


def test_a_compressed_body_keeps_the_bytes_the_signature_covers(hosted):
    async def run():
        async with _connected(_adapter()) as (client, url):
            order = _signed({}, **{"Content-Encoding": "gzip"})
            async with client.post(url, **order) as reply:
                assert reply.status == 202
                assert (await reply.json())["size"] == len(order["data"])

    asyncio.run(run())


def test_repeated_headers_are_joined(hosted):
    async def run():
        async with _connected(_adapter()) as (client, url):
            order = _signed({})
            headers = [*order["headers"].items(), ("X-Tag", "a"), ("X-Tag", "b")]
            async with client.post(url, data=order["data"], headers=headers) as reply:
                assert (await reply.json())["tags"] == "a, b"

    asyncio.run(run())


def test_a_failing_or_slow_handler_answers_without_leaking_its_error(hosted, monkeypatch, caplog):
    monkeypatch.setattr(plugin_webhook, "HANDLER_TIMEOUT_SECONDS", 2.0)

    async def run():
        async with _connected(_adapter()) as (client, url):
            async with client.post(url, **_signed({"raise": True})) as reply:
                assert (reply.status, await reply.text()) == (500, "Internal error")
            async with _gate() as gate:
                async with client.post(url, **_signed({"wait": gate.port})) as reply:
                    assert reply.status == 503
                assert gate.started.is_set()
            async with client.post(url, **_signed({})) as reply:
                assert reply.status == 202

    asyncio.run(run())
    assert not [row for row in caplog.records if row.levelname == "WARNING" and "private text" in row.getMessage()]


def test_a_handler_that_outlives_its_answer_keeps_its_slot_not_the_sender(hosted, monkeypatch, caplog):
    monkeypatch.setattr(plugin_webhook, "HANDLER_TIMEOUT_SECONDS", 2.0)
    monkeypatch.setattr(plugin_webhook, "_MAX_RUNNING", 1)

    async def run():
        async with _connected(_adapter()) as (client, url), _gate() as gate:
            if not hosted:  # an ordinary handler is cancelled, which frees its slot
                async with client.post(url, **_signed({"wait": gate.port})) as reply:
                    assert reply.status == 503
                async with client.post(url, **_signed({})) as reply:
                    assert reply.status == 202
                gate.started.clear()
            async with asyncio.timeout(10):
                async with client.post(url, **_signed({"wait": gate.port, "stubborn": True, "raise": True})) as reply:
                    assert reply.status == 503
                assert gate.started.is_set()
                async with client.post(url, **_signed({})) as reply:
                    assert reply.status == 503  # the only slot is still taken
            gate.release.set()
            async with client.post(url, **_signed({})) as reply:
                assert reply.status == 202

    asyncio.run(run())
    assert not [row for row in caplog.records if row.levelname in ("WARNING", "ERROR") and (
        row.exc_info or "private text" in row.getMessage())]


def test_disconnecting_answers_running_requests_at_once(hosted):
    async def run():
        adapter = _adapter()
        assert await adapter.connect()
        slots = adapter._webhook._slots
        async with ClientSession() as client, _gate() as gate:
            url = f"{adapter._bound_listener_base}/hook"
            pending = asyncio.ensure_future(client.post(url, **_signed({"wait": gate.port, "text": "late"})))
            async with asyncio.timeout(10):
                await gate.started.wait()
                await adapter.disconnect()
                assert (await pending).status == 503
        await async_wait_until(lambda: slots._value == plugin_webhook._MAX_RUNNING, what="the handler ended")
        assert adapter.received == []

    asyncio.run(run())


def test_a_reported_failure_closes_the_endpoint(hosted, monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()  # where a hosted transport's callbacks run
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))
        adapter = _adapter()
        gone = asyncio.Event()

        async def fatal(failed):
            await failed.disconnect()
            gone.set()

        adapter.set_fatal_error_handler(fatal)
        assert await adapter.connect()
        async with ClientSession() as client:
            async with asyncio.timeout(10):
                async with client.post(f"{adapter._bound_listener_base}/hook", **_signed({"fail": True})) as reply:
                    assert reply.status == 503
                await gone.wait()
        assert adapter._webhook is None

    asyncio.run(run())


def test_a_taken_port_or_a_bad_setting_is_reported(hosted):
    async def run():
        first = _adapter()
        async with _connected(first):
            port = int(first._bound_listener_base.rsplit(":", 1)[1])
            second = _adapter("rival", hook_port=port)
            assert not await second.connect()
            assert second.fatal_error_code == "bind_failed" and second.fatal_error_retryable
        for extra, name in (({"hook_port": "http"}, "hook_port"), ({"hook_path": "/{any}"}, "hook_path"),
                            ({"hook_path": "/a/../b"}, "hook_path")):
            adapter = _adapter(**extra)
            assert not await adapter.connect()
            assert adapter.fatal_error_code == "webhook_settings" and name in adapter.fatal_error_message

    asyncio.run(run())


def test_a_transport_that_does_not_connect_leaves_no_listener(install, monkeypatch):
    monkeypatch.setenv("HOOK_CONNECT", "fail")
    assert not install({}).failed_loads()

    async def run():
        adapter = _adapter()
        assert not await adapter.connect()
        async with ClientSession() as client:
            with pytest.raises(OSError):
                await client.post(f"{adapter._bound_listener_base}/hook")

    asyncio.run(run())


def test_settings_that_open_no_port_and_platforms_without_a_webhook_are_unchanged(hosted):
    async def run():
        for adapter in (_adapter(mode="socket"), _adapter("legacy")):
            assert await adapter.connect()
            assert adapter._webhook is None and getattr(adapter, "_bound_listener_base", None) is None
            await adapter.disconnect()
        legacy = _adapter("legacy")
        legacy._shared_listener_profile = "coder"
        assert not await legacy.connect()
        assert legacy.fatal_error_code == "multiplex_no_shared_listener"

    asyncio.run(run())
    assert platform_serves_profile_prefix("hook") and not platform_serves_profile_prefix("legacy")


def test_the_environment_can_supply_host_port_and_path(hosted):
    config = PlatformConfig(enabled=True, extra=platform_registry.get("hook").env_enablement_fn())
    adapter = platform_registry.create_adapter("hook", config)
    endpoint = adapter.webhook_endpoint()
    assert (endpoint.host, endpoint.port, endpoint.path) == ("127.0.0.1", 0, "/seeded")


@pytest.fixture
def served(hosted, tmp_path, monkeypatch):
    """The default profile's webhook listener in front of two other profiles."""
    root = tmp_path / ".hermes"
    homes = {name: root / "profiles" / name for name in ("coder", "ops")}
    for home in homes.values():
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}")
    monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve", lambda multiplex: [("default", root), *homes.items()])
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: homes.get(name, root))
    runner = SimpleNamespace(config=GatewayConfig(multiplex_profiles=True), adapters={}, _profile_adapters={})

    @contextlib.asynccontextmanager
    async def listener():
        front = WebhookAdapter(PlatformConfig(enabled=True, extra={"routes": {}}))
        front.gateway_runner = runner
        app = web.Application()
        app.router.add_route("*", "/p/{profile}/{tail:.*}", front._handle_profile_ingress)
        async with TestClient(TestServer(app)) as client:
            yield client

    def share(adapter, profile):
        adapter.gateway_runner = runner
        adapter._shared_listener_profile = profile
        return adapter

    def publish(profile, adapter):
        runner._profile_adapters.setdefault(profile, {})[adapter.platform] = adapter

    return SimpleNamespace(listener=listener, share=share, publish=publish, homes=homes)


def test_another_profile_is_served_on_the_shared_listener_in_its_own_scope(served):
    async def run():
        coder = served.share(_adapter(hook_port=1), "coder")
        assert await coder.connect(), coder.fatal_error_message
        served.publish("coder", coder)
        assert coder._webhook._runner is None  # nothing bound
        async with served.listener() as client:
            reply = await client.post("/p/coder/hook", **_signed({"text": "hi"}))
            assert reply.status == 202
            body = await reply.json()
            assert body["path"] == "/hook"
            for encoding, status in (("gzip", 415), ("identity, br", 415), (" Identity , identity", 202)):
                order = _signed({}, **{"Content-Encoding": encoding})
                assert (await client.post("/p/coder/hook", **order)).status == status
            assert (await client.get("/p/coder/hook")).status == 405
            assert (await client.post("/p/coder/hook", data=b"x" * 2001)).status == 413
            assert (await client.post("/p/ops/hook", **_signed({}))).status == 404
            await coder.disconnect()
            assert (await client.post("/p/coder/hook", **_signed({}))).status == 404
        assert coder.received == ["hi"]
        return body["home"]

    home = asyncio.run(run())
    if plugins.get_plugin_manager()._running_plugin_host() is None:
        assert home == str(served.homes["coder"])


def test_a_path_never_shadows_another_platform_of_the_profile(served):
    async def run():
        async def native(_request):
            return web.Response(text="native")

        def core(name, path, profile="coder"):
            adapter = served.share(SimpleNamespace(platform=Platform(name)), profile)
            app = web.Application()
            app.router.add_post(path, native)
            publish_shared_ingress(adapter, app, path)
            served.publish(profile, adapter)

        core("msgraph_webhook", "/{kind}/in")
        blocked = served.share(_adapter(hook_path="/any/in"), "coder")
        assert not await blocked.connect()
        assert blocked.fatal_error_code == "webhook_path_in_use" and not blocked.fatal_error_retryable

        # Both connect before either is published, as adapters of one profile do at boot.
        first, rival = (served.share(_adapter(name), "coder") for name in ("hook", "rival"))
        assert await first.connect() and not await rival.connect()
        assert rival.fatal_error_code == "webhook_path_in_use"
        served.publish("coder", first)
        other = served.share(_adapter("rival"), "ops")  # another profile's path is its own
        assert await other.connect()
        core("bluebubbles", "/hook")  # a built-in that comes up later still keeps its path
        async with served.listener() as client:
            assert await (await client.post("/p/coder/hook", **_signed({}))).text() == "native"

        await first.disconnect()
        await other.disconnect()

        # The path is free again, and a platform's own new connection may take it over from its old one.
        old, new = (served.share(_adapter("rival"), "ops") for _ in range(2))
        assert await old.connect() and await new.connect()
        served.publish("ops", new)
        await old.disconnect()
        async with served.listener() as client:
            assert (await client.post("/p/ops/hook", **_signed({}))).status == 202
        await new.disconnect()

    asyncio.run(run())


@pytest.mark.parametrize("record, reason", [
    (None, "not installed from the Hermes plugin catalog"),
    ({"tier": "community"}, "is tier community"),
    ({"pin": ""}, "not at the catalog's reviewed pin"),
])
def test_only_reviewed_plugins_may_declare_one(install, record, reason):
    (failure,) = install(record).failed_loads()
    assert "webhook" in failure.error and reason in failure.error
    assert platform_registry.get("hook") is None


def test_a_transport_without_the_method_is_refused(install):
    assert not install({}, _SOURCE.replace('("hook", Hook, SPEC)', '("hook", Plain, SPEC)')).failed_loads()
    with pytest.raises(TypeError, match="needs a transport with webhook"):
        platform_registry.get("hook").adapter_factory(PlatformConfig(enabled=True))


def test_the_record_of_the_owning_profile_decides(tmp_path):
    traits = PlatformTraits(listen_port=("p", 1), webhook=WebhookSpec(host_key="h", path_key="w", default_path="/x"))
    reviewed, other = tmp_path / "reviewed", tmp_path / "other"
    for home in (reviewed, other):
        (home / "plugins" / "hook").mkdir(parents=True)
    _record(reviewed)

    def refused(owner, active):
        manifest = PluginManifest(name="hook", key="hook", source="user", path=str(owner / "plugins" / "hook"))
        token = set_hermes_home_override(active)
        try:
            return bool(webhook_refusal(manifest, traits, owner))
        finally:
            reset_hermes_home_override(token)

    assert not refused(reviewed, active=other) and refused(other, active=reviewed)


@pytest.mark.parametrize("fields", [
    {"default_path": "hook"}, {"default_path": "/{x}"}, {"max_body_bytes": 0}, {"max_body_bytes": 2**30},
    {"host_key": ""}, {"default_host": ""},
])
def test_a_malformed_declaration_is_refused(fields):
    with pytest.raises(ValueError):
        WebhookSpec(**{"host_key": "h", "path_key": "w", "default_path": "/x", **fields})


def test_a_webhook_needs_a_port_setting():
    with pytest.raises(ValueError, match="listen_port"):
        PlatformTraits(webhook=WebhookSpec(host_key="h", path_key="w", default_path="/x"))
