"""Plugins that consume verified Microsoft Graph notifications: real adapter, HTTP listener and plugin loaders."""

import asyncio
import json
import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiohttp
import hermes_yaml as yaml
import pytest

from gateway.config import PlatformConfig
from gateway.platforms import ingress_consumer
from gateway.platforms.msgraph_webhook import MSGraphWebhookAdapter
from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins_loader import _plugin_home_scope
from hermes_sdk import Plugin
from tests.waiting import async_wait_until

_SECRET = "expected-client-state"
_SOURCE = "msgraph_webhook"

_CONSUMER = """
import json, os, socket
from hermes_sdk import Plugin

plugin = Plugin()

@plugin.ingress_consumer("msgraph_webhook")
{prefix}def take(services, n):
    if n.payload["resource"] == "hang":
        with socket.create_connection(("127.0.0.1", n.payload["resourceData"]["port"])) as gate:
            gate.recv(1)  # until the test closes its end
    if n.payload["resource"] == "broken" and not (services.data_dir / "fixed").exists():
        raise RuntimeError("store unavailable")
    services.data_dir.mkdir(parents=True, exist_ok=True)
    with open(services.data_dir / "seen.jsonl", "a") as out:
        out.write(json.dumps([os.getpid(), n.source, n.notification_id, dict(n.payload),
                              services.secrets.get("GRAPH_APP_SECRET")]) + "\\n")
"""


def _record(tier="official", pin="a" * 40):
    return {"catalog": {"name": "meetings", "repo": "https://example.com/r", "tier": tier, "sha": "a" * 40, "pin": pin}}


def _home(root: Path, sources: dict[str, str], *, records=None, isolation="in_process", declares=(_SOURCE,)) -> Path:
    (root / "plugins").mkdir(parents=True)
    for name, source in sources.items():
        package = root / "plugins" / name
        package.mkdir()
        (package / "plugin.yaml").write_text(yaml.safe_dump({
            "name": name, "version": "1.0", "provides_ingress": list(declares), "requires_env": ["GRAPH_APP_SECRET"],
        }), encoding="utf-8")
        (package / "__init__.py").write_text(source, encoding="utf-8")
    records = {name: _record() for name in sources} if records is None else records
    (root / "plugins" / ".install-metadata.json").write_text(json.dumps(records), encoding="utf-8")
    (root / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": list(sources), "isolation": isolation}}), encoding="utf-8")
    (root / ".env").write_text(f"GRAPH_APP_SECRET=secret-of-{root.name}\n", encoding="utf-8")
    return root


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    """Homes under one temp root; the first is the launch profile. Their managers are unloaded afterwards."""
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))
    (tmp_path / "bundled").mkdir()
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "bundled")
    homes = []

    def make(name: str, sources: dict[str, str], **options) -> Path:
        home = _home(tmp_path / name, sources, **options)
        if not homes:
            monkeypatch.setenv("HERMES_HOME", str(home))
        homes.append(home)
        _manager(home).discover_and_load(force=True)
        return home

    yield make
    for home in homes:
        manager = _manager(home)
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _manager(home: Path):
    with _plugin_home_scope(home):
        return plugins.get_plugin_manager()


class _Listener:
    """A connected adapter of one profile. ``turns`` counts what would have reached the agent."""

    def __init__(self, home: Path) -> None:
        self.home, self.turns = home, []
        self.adapter = MSGraphWebhookAdapter(PlatformConfig(
            enabled=True, extra={"host": "127.0.0.1", "port": 0, "client_state": _SECRET}))

    async def __aenter__(self):
        async def admit(event):
            self.turns.append(event)

        self.adapter._admit_notification = admit
        with _plugin_home_scope(self.home):
            assert await self.adapter.connect()
        return self

    async def __aexit__(self, *_exc):
        await self.adapter.disconnect()

    async def post(self, *items: dict) -> int:
        body = {"value": [{"subscriptionId": "s", "clientState": _SECRET, **item} for item in items]}
        async with aiohttp.ClientSession() as client:
            async with client.post(self.adapter._bound_listener_base + "/msgraph/webhook", json=body) as response:
                return response.status

    def seen(self, plugin: str = "meetings") -> list[list]:
        return [json.loads(line) for file in (self.home / "plugin-data").glob(f"*{plugin}*/seen.jsonl")
                for line in file.read_text(encoding="utf-8").splitlines()]


@pytest.mark.anyio
@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("prefix", ["", "async "])
async def test_the_consumer_takes_verified_notifications_instead_of_the_agent(profiles, isolation, prefix):
    home = profiles("work", {"meetings": _CONSUMER.format(prefix=prefix)}, isolation=isolation)
    assert not _manager(home).failed_loads()
    host = _manager(home)._running_plugin_host()
    pid = host.info["pid"] if host else os.getpid()
    assert (host is not None) == (isolation == "host")
    async with _Listener(home) as listener:
        assert await listener.post({"id": "forged", "resource": "a", "clientState": "wrong"}) == 403
        assert listener.seen() == []
        assert await listener.post({"id": "n1", "resource": "a", "resourceData": {"id": "m"}}) == 202
        assert await listener.post({"id": "n1", "resource": "a"}) == 202  # Graph's repeat of an accepted one
        assert listener.seen() == [[pid, _SOURCE, "n1", {
            "id": "n1", "subscriptionId": "s", "resource": "a", "resourceData": {"id": "m"}}, "secret-of-work"]]

        assert await listener.post({"id": "n2", "resource": "broken"}) == 503
        (next((home / "plugin-data").glob("*meetings*")) / "fixed").touch()
        assert await listener.post({"id": "n2", "resource": "broken"}) == 202
        assert await listener.post({"resource": "no-id"}) == 202
        ids = [row[2] for row in listener.seen()]
        assert ids[:2] == ["n1", "n2"] and ids[2].startswith("sha1:")
        assert _SECRET not in json.dumps(listener.seen())
        assert listener.turns == []


@pytest.mark.anyio
@pytest.mark.parametrize("isolation", ["in_process", "host"])
async def test_a_consumer_that_takes_too_long_makes_graph_retry(profiles, monkeypatch, isolation):
    home = profiles("work", {"meetings": _CONSUMER.format(prefix="")}, isolation=isolation)
    monkeypatch.setattr(ingress_consumer, "DELIVERY_TIMEOUT_SECONDS", 3.0)
    async with _Listener(home) as listener:
        with socket.create_server(("127.0.0.1", 0)) as gate:
            gate.settimeout(30)
            hang = {"id": "slow", "resource": "hang", "resourceData": {"port": gate.getsockname()[1]}}
            assert await listener.post(hang) == 503
            held, _ = await asyncio.to_thread(gate.accept)  # the handler did start, and still waits
            with held:
                monkeypatch.setattr(ingress_consumer, "DELIVERY_TIMEOUT_SECONDS", 30.0)
                assert await listener.post({"id": "next", "resource": "a"}) == 202  # a stuck call blocks no other
                assert [row[2] for row in listener.seen()] == ["next"]
        await async_wait_until(lambda: len(listener.seen()) == 2, what="the released handler to finish")
        assert listener.turns == []


def _hung(started: list, release: threading.Event):
    def take(_notification):
        started.append(1)
        assert release.wait(60)

    return take


@pytest.mark.anyio
async def test_a_reloaded_consumer_shares_the_slots_its_hung_calls_hold(tmp_path, monkeypatch):
    release, started, after = threading.Event(), [], []
    limit = ingress_consumer._MAX_RUNNING
    old = ingress_consumer.IngressConsumer(_SOURCE, "meetings", _hung(started, release), tmp_path)
    monkeypatch.setattr(ingress_consumer, "DELIVERY_TIMEOUT_SECONDS", 2.0)
    try:
        assert {type(result) for result in await asyncio.gather(
            *(old.deliver(None) for _ in range(limit)), return_exceptions=True)} == {TimeoutError}
        assert len(started) == limit
        reloaded = ingress_consumer.IngressConsumer(_SOURCE, "meetings", after.append, tmp_path)
        other = ingress_consumer.IngressConsumer(_SOURCE, "meetings", after.append, tmp_path / "other")
        # A second event loop meets the same limit; another profile has its own.
        results = await asyncio.gather(reloaded.deliver(1), asyncio.to_thread(asyncio.run, reloaded.deliver(2)),
                                       other.deliver(3), return_exceptions=True)
        assert [type(result) for result in results] == [TimeoutError, TimeoutError, type(None)] and after == [3]
    finally:
        release.set()
    monkeypatch.setattr(ingress_consumer, "DELIVERY_TIMEOUT_SECONDS", 30.0)
    await reloaded.deliver(4)  # the slots come back when the calls end
    assert after == [3, 4]


@pytest.mark.anyio
async def test_a_hung_consumer_leaves_the_default_workers_free(tmp_path):
    release, started = threading.Event(), []
    default = ThreadPoolExecutor(1)
    asyncio.get_running_loop().set_default_executor(default)
    consumer = ingress_consumer.IngressConsumer(_SOURCE, "meetings", _hung(started, release), tmp_path)
    call = asyncio.ensure_future(consumer.deliver(None))
    try:
        await async_wait_until(lambda: started, what="the consumer to start")
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), 5) == "free"
    finally:
        release.set()
        await call


@pytest.mark.anyio
async def test_an_async_consumer_keeps_its_slot_until_it_finishes(tmp_path):
    limit = ingress_consumer._MAX_RUNNING
    gates, started, running, peaks = [asyncio.Event() for _ in range(limit + 2)], [], set(), []

    async def take(number):
        started.append(number)
        running.add(number)
        peaks.append(len(running))
        try:
            await gates[number].wait()
        finally:
            running.remove(number)

    consumer = ingress_consumer.IngressConsumer(_SOURCE, "meetings", take, tmp_path)
    calls = [asyncio.ensure_future(consumer.deliver(number)) for number in range(limit + 1)]
    try:
        await async_wait_until(lambda: len(started) == limit, what="every slot to be taken")
        gates[0].set()
        await calls[0]
        await async_wait_until(lambda: limit in started, what="the waiting call to start")
        calls[1].cancel()  # as at the timeout
        await asyncio.wait([calls[1]], timeout=5)
        calls.append(asyncio.ensure_future(consumer.deliver(limit + 1)))
        await async_wait_until(lambda: limit + 1 in started, what="the cancelled call's slot")
        assert max(peaks) == limit
    finally:
        for gate in gates:
            gate.set()
        await asyncio.gather(*calls, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize("record", [
    None, _record("community"), _record(pin=None), {**_record(), "allow_removed": True}])
async def test_an_unreviewed_plugin_cannot_take_or_silence_the_source(profiles, record):
    home = profiles("work", {"meetings": _CONSUMER.format(prefix="")},
                    records={"meetings": record} if record else {})
    (failed,) = _manager(home).failed_loads()
    assert "tier verified or official" in failed.error
    async with _Listener(home) as listener:
        assert await listener.post({"id": "n1", "resource": "a"}) == 202
        assert len(listener.turns) == 1 and listener.seen() == []


@pytest.mark.anyio
async def test_a_declared_consumer_that_failed_to_load_keeps_notifications_from_the_agent(profiles, caplog):
    home = profiles("work", {"meetings": "raise RuntimeError('missing dependency')"})
    async with _Listener(home) as listener:
        for item in ("n1", "n2"):
            assert await listener.post({"id": item, "resource": "a"}) == 202
        assert listener.turns == []
        assert len([r for r in caplog.records if "'meetings' consumes Graph notifications" in r.getMessage()]) == 1
        # Turning the plugin off gives the notifications back to the agent, without a reconnect.
        (home / "config.yaml").write_text("plugins: {enabled: []}\n", encoding="utf-8")
        _manager(home).discover_and_load(force=True)
        assert await listener.post({"id": "n3", "resource": "a"}) == 202
        assert len(listener.turns) == 1


@pytest.mark.anyio
async def test_a_source_has_one_consumer_and_reloads_leave_it_in_place(profiles, monkeypatch):
    source = _CONSUMER.format(prefix="")
    home = profiles("work", {"meetings": source, "second": source})
    manager = _manager(home)
    (failed,) = manager.failed_loads()
    assert "which plugin 'meetings' consumes" in failed.error
    async with _Listener(home) as listener:
        manager.discover_and_load(force=True)
        assert await listener.post({"id": "n1", "resource": "a"}) == 202
        assert [row[2] for row in listener.seen()] == ["n1"] and not listener.seen("second")

        monkeypatch.setattr(ingress_consumer, "_SWEEP_WAIT_SECONDS", 2.0)
        held, release = threading.Event(), threading.Event()

        def sweep():
            with manager._discovery_lock:
                held.set()
                release.wait(60)

        thread = threading.Thread(target=sweep)
        thread.start()
        try:
            assert await asyncio.to_thread(held.wait, 30)
            assert await listener.post({"id": "n2", "resource": "a"}) == 503  # half-loaded: Graph sends it again
        finally:
            release.set()
            thread.join()
        assert await listener.post({"id": "n2", "resource": "a"}) == 202
        assert [row[2] for row in listener.seen()] == ["n1", "n2"] and listener.turns == []


@pytest.mark.anyio
async def test_each_profile_uses_its_own_consumer_home_and_secrets(profiles):
    source = _CONSUMER.format(prefix="")
    launch, other = profiles("launch", {"meetings": source}), profiles("other", {"meetings": source})
    plain = profiles("plain", {})
    async with _Listener(launch) as first, _Listener(other) as second, _Listener(plain) as third:
        for item, listener in (("n1", first), ("n2", second), ("n3", third)):
            assert await listener.post({"id": item, "resource": "a"}) == 202
        assert [(row[2], row[4]) for row in first.seen()] == [("n1", "secret-of-launch")]
        assert [(row[2], row[4]) for row in second.seen()] == [("n2", "secret-of-other")]
        assert (len(first.turns), len(second.turns), len(third.turns)) == (0, 0, 1)


@pytest.mark.anyio
async def test_a_native_scheduler_keeps_its_notifications(profiles):
    home = profiles("work", {"meetings": _CONSUMER.format(prefix="")})
    async with _Listener(home) as listener:
        taken = []
        listener.adapter.set_notification_scheduler(lambda raw, event: taken.append((raw["clientState"], event.text)))
        assert await listener.post({"id": "n1", "resource": "a"}) == 202
        assert taken[0][0] == _SECRET and listener.seen() == [] and listener.turns == []


def test_the_source_must_be_supported_and_declared(profiles):
    with pytest.raises(ValueError, match="Unsupported webhook source"):
        Plugin().ingress_consumer("webhook")(lambda services, n: None)
    plugin = Plugin()
    plugin.ingress_consumer(_SOURCE)(lambda services, n: None)
    with pytest.raises(ValueError, match="Duplicate endpoint"):
        plugin.ingress_consumer(_SOURCE)(lambda services, n: None)
    home = profiles("work", {"meetings": _CONSUMER.format(prefix="")}, declares=())
    (failed,) = _manager(home).failed_loads()
    assert "provides_ingress: [msgraph_webhook]" in failed.error


@pytest.mark.parametrize("declares, source, ok, warned", [
    ((_SOURCE,), _CONSUMER.format(prefix=""), True, False),
    ((), _CONSUMER.format(prefix=""), False, False),
    ((_SOURCE,), "def register(ctx): pass\n", True, True),
])
def test_validation_compares_the_manifest_with_the_declared_consumer(tmp_path, declares, source, ok, warned):
    home = _home(tmp_path / "work", {"meetings": source}, declares=declares)
    report = validate_plugin_dir(home / "plugins" / "meetings")
    (check,) = [row for row in report.checks if row[0] == "declared ingress"]
    assert check[1] is ok and (ok or _SOURCE in check[2])
    assert any("provides_ingress declares msgraph_webhook" in line for line in report.warnings) is warned
