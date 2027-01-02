"""``SessionService.active_clients``: gateway-wide client presence for bundled and reviewed catalog plugins.

Driven through real gateway connections and the turn-end hook, with the plugin in-process and hosted.
"""

import asyncio
import contextvars
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from agent.delegation_context import delegated_child_context
from hermes_cli import plugins
from hermes_cli.plugins_context import PluginContext
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_sdk.services import ClientPresence, SessionService
from hermes_sdk.testing import FakeServices, FakeSession
from tests.gateway.test_session_presence import _Client, _peer, _profiles
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_PLUGIN = """
import json
import os
import threading
from dataclasses import asdict
from pathlib import Path

from hermes_sdk import Plugin, hooks

plugin = Plugin()
OUT = Path(__file__).with_name("seen.jsonl")


def read(session):
    try:
        clients = session.active_clients
    except PermissionError as refusal:
        return str(refusal)
    assert isinstance(clients, tuple)
    return [asdict(client) for client in clients]


@plugin.on(hooks.turn.end)
def ended(ctx, event):
    seen = {"pid": os.getpid(), "hook": read(ctx.session)}
    worker = threading.Thread(target=lambda: seen.update(thread=read(ctx.session)))
    worker.start()
    worker.join()
    with OUT.open("a", encoding="utf-8") as out:
        out.write(json.dumps(seen) + "\\n")
"""


def _record(home: Path, tier: str = "official", **changes: Any) -> None:
    """The installer-owned record of a catalog install of ``watcher`` under *home*."""
    sha = "a" * 40
    block = {"name": "watcher", "repo": "https://github.com/example/watcher", "tier": tier, "pin": sha, "sha": sha}
    record = {"source": block["repo"], "revision": sha, "pinned": True, "catalog": {**block, **changes}}
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"watcher": record}), encoding="utf-8")


@pytest_asyncio.fixture
async def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SimpleNamespace]:
    """One gateway serving two profiles: a Desktop in the launch profile and a Webapp in ``beta`` only."""
    from gateway.session_authorities import SessionAuthorities
    from gateway.session_controls import AuthorityConnection

    launch, beta, desktop = await _profiles(tmp_path, monkeypatch)
    served = SessionAuthorities(launch.profile_id, multiplexed=True)
    served.add(launch.profile_id, launch)
    served.add(beta.profile_id, beta, name="beta")
    launch.runner.session_authorities = beta.runner.session_authorities = served
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: launch.runner)
    webapp = _Client.__new__(_Client)
    webapp.transport, webapp._rid = _peer({}), 0
    webapp.connection = AuthorityConnection(beta, webapp.transport, {"user_id": "owner"})
    try:
        await desktop.call("client.capabilities", client={"name": "hermes-desktop", "kind": "desktop"})
        await webapp.call("client.capabilities", client={"name": "hermes-webapp", "kind": "webapp"})
        for client, basis, can_alert in ((desktop, "system", True), (webapp, "page", False)):
            reply = await client.call("client.activity", sessions=["other"], idle_seconds=3, basis=basis, can_alert=can_alert)
            assert reply["result"] == {}
        yield SimpleNamespace(home=Path(launch.profile_id), beta=Path(beta.profile_id), desktop=desktop, webapp=webapp)
    finally:
        await webapp.connection.close()
        await desktop.connection.close()


def _end_turn(manager: plugins.PluginManager, home: Path) -> dict[str, Any]:
    out = home / "plugins" / "watcher" / "seen.jsonl"
    out.unlink(missing_ok=True)
    manager.invoke_hook("on_session_end", session_id="another-chat", turn_id="t", completed=True)
    (line,) = out.read_text(encoding="utf-8").splitlines()
    return json.loads(line)


@pytest.mark.asyncio
@pytest.mark.platforms("any")  # the host is a child process
@pytest.mark.parametrize("isolation", ["in_process", "host"])
async def test_a_turn_hook_sees_every_live_client_without_identifying_fields(
    gateway: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolation: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"watcher": _PLUGIN}, isolation=isolation)
    assert home == gateway.home
    _record(home)
    manager = plugins.PluginManager()
    manager.discover_and_load()

    def in_child() -> dict[str, Any]:
        with delegated_child_context("child"):
            return _end_turn(manager, home)

    def kinds(rows: list[dict[str, Any]]) -> list[str]:
        return sorted(row["kind"] for row in rows)

    try:
        assert not manager.failed_loads()
        seen = await asyncio.to_thread(_end_turn, manager, home)
        assert (seen["pid"] != os.getpid()) is (isolation == "host")
        rows = sorted(seen["hook"], key=lambda row: row["kind"])
        assert all(3 <= row.pop("idle_seconds") < 120 for row in rows)
        hidden = {"name": None, "connection_id": ""}
        assert rows == [
            {"kind": "desktop", "basis": "system", "can_alert": True, **hidden},
            {"kind": "webapp", "basis": "page", "can_alert": False, **hidden},
        ]
        # A plugin's own thread has no turn context; gateway-wide presence does not need one.
        assert kinds(seen["thread"]) == ["desktop", "webapp"]
        unbound = await asyncio.to_thread(contextvars.Context().run, _end_turn, manager, home)
        assert kinds(unbound["hook"]) == ["desktop", "webapp"]

        assert (await asyncio.to_thread(in_child))["hook"] == []
        await gateway.webapp.connection.close()
        assert kinds((await asyncio.to_thread(_end_turn, manager, home))["hook"]) == ["desktop"]
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: None)
        assert (await asyncio.to_thread(_end_turn, manager, home))["hook"] == []
    finally:
        manager.unload()
        if isolation == "host":
            manager._plugin_host().shutdown()


@pytest.mark.asyncio
@pytest.mark.platforms("any")  # the host is a child process
@pytest.mark.parametrize("isolation", ["in_process", "host"])
async def test_an_unreviewed_plugin_is_refused_with_the_reason(
    gateway: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolation: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"watcher": _PLUGIN}, isolation=isolation)
    manager = plugins.PluginManager()
    manager.discover_and_load()
    try:
        assert not manager.failed_loads()
        refusal = (await asyncio.to_thread(_end_turn, manager, home))["hook"]
        assert "gateway-wide client presence" in refusal and "not installed from the Hermes plugin catalog" in refusal
        _record(home, tier="community")
        assert "tier community" in (await asyncio.to_thread(_end_turn, manager, home))["hook"]
        _record(home, pin="")
        assert "reviewed pin" in (await asyncio.to_thread(_end_turn, manager, home))["hook"]
        _record(home, tier="verified")
        assert len((await asyncio.to_thread(_end_turn, manager, home))["hook"]) == 2
    finally:
        manager.unload()
        if isolation == "host":
            manager._plugin_host().shutdown()


@pytest.mark.asyncio
async def test_the_gate_reads_the_owning_profile_s_install_record(gateway: SimpleNamespace) -> None:
    """The same plugin name can be reviewed in one profile and a local copy in another."""
    for home in (gateway.home, gateway.beta):
        (home / "plugins" / "watcher").mkdir(parents=True)
    _record(gateway.beta)

    def read(owner: Path, calling: Path) -> list[dict[str, Any]]:
        manifest = plugins.PluginManifest(name="watcher", source="user", path=str(owner / "plugins" / "watcher"))
        manager = plugins.PluginManager(scope_key=str(owner), owner_home=owner)
        token = set_hermes_home_override(calling)
        try:
            return PluginContext(manifest, manager).sessions.active_clients()
        finally:
            reset_hermes_home_override(token)

    assert len(read(gateway.beta, calling=gateway.home)) == 2
    with pytest.raises(PermissionError, match="gateway-wide client presence"):
        read(gateway.home, calling=gateway.beta)


def test_the_fake_and_a_service_without_a_host_answer() -> None:
    client = ClientPresence(kind="desktop", idle_seconds=1.0, basis="system", can_alert=True)
    fake = FakeSession("s", active_clients=[client])
    services, session = FakeServices(session=fake), fake.to_session_service()
    assert (session.active_clients, session.viewers) == ((client,), ())
    services.dispose()
    with pytest.raises(RuntimeError, match="disposed"):
        _ = session.active_clients

    def unused(*args: object) -> None:
        return None

    bare = SessionService("s", unused, unused, unused, unused, unused, unused, unused)  # type: ignore[arg-type]
    assert bare.active_clients == ()
