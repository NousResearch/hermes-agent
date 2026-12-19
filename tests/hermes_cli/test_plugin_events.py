"""Public event bridge for plugin backends (#116305 item 8, salvage of #116419).

A plugin backend pushes events to its own desktop half through
``hermes_cli.plugin_events`` instead of importing
``tui_gateway.server._broadcast_global_event``.
"""
from __future__ import annotations

import pytest

from hermes_cli import plugin_events


class _Peer:
    """A connected client as the gateway sees it (``tui_gateway.transport.Transport``)."""

    def __init__(self):
        self.frames: list[dict] = []

    def write(self, obj: dict) -> bool:
        self.frames.append(obj)
        return True

    def close(self) -> None:
        pass


def test_broadcast_reaches_a_registered_client_as_a_namespaced_global_event():
    from tui_gateway import server

    peer = _Peer()
    server.register_live_transport(peer)
    try:
        plugin_events.broadcast_plugin_event("rss-reader", "feed.updated", {"count": 3})
        plugin_events.broadcast_plugin_event("kanban", "changed")
    finally:
        server.unregister_live_transport(peer)

    assert peer.frames == [
        {"jsonrpc": "2.0", "method": "event",
         "params": {"type": "plugin.rss-reader.feed.updated", "session_id": "", "payload": {"count": 3}}},
        {"jsonrpc": "2.0", "method": "event",
         "params": {"type": "plugin.kanban.changed", "session_id": "", "payload": {}}},
    ]


def test_broadcast_from_a_turn_isolation_child_reaches_the_parent_gateways_clients(monkeypatch):
    """``dashboard.turn_isolation`` runs plugin agent-side code (tools, hooks, slash commands) in the
    compute-host child, where no client is connected: the frame must ride the host pipe to the parent
    ``hermes serve`` and fan out there instead of dying at ``logger.debug``."""
    import io
    import json
    import os
    import threading

    from tui_gateway import server
    from tui_gateway import compute_host

    monkeypatch.setenv("HERMES_COMPUTE_HOST_HEARTBEAT_SECS", "0")
    monkeypatch.setenv("HERMES_COMPUTE_HOST_CHILD", "0")
    child_stdout = io.StringIO()
    stdin_r, stdin_w = os.pipe()
    child = threading.Thread(
        target=compute_host.run_host, kwargs={"stdin": os.fdopen(stdin_r), "stdout": child_stdout}, daemon=True)
    child.start()
    try:
        deadline = threading.Event()
        for _ in range(100):  # the child registers its transport right after ``hello``
            if any(isinstance(t, compute_host._HostTransport) for t in list(server._live_transports)):
                break
            deadline.wait(0.05)
        plugin_events.broadcast_plugin_event("rss-reader", "feed.updated", {"count": 3})
    finally:
        os.close(stdin_w)
        child.join(timeout=10)
    assert not child.is_alive()
    assert not any(isinstance(t, compute_host._HostTransport) for t in list(server._live_transports))

    piped = [json.loads(line) for line in child_stdout.getvalue().splitlines()]
    relayed = [f for f in piped if f.get("type") == "rpc"]
    assert len(relayed) == 1 and relayed[0]["sid"] == ""

    # Parent side: the supervisor hands the child's frame to the bridge, which must broadcast it.
    peer = _Peer()
    server.register_live_transport(peer)
    try:
        server._relay_compute_host_rpc(relayed[0]["message"])
    finally:
        server.unregister_live_transport(peer)
    assert [f["params"]["type"] for f in peer.frames] == ["plugin.rss-reader.feed.updated"]
    assert peer.frames[0]["params"]["payload"] == {"count": 3}


def test_broadcast_without_a_gateway_module_is_a_logged_no_op(monkeypatch, caplog):
    """A plugin-only process (``hermes plugins validate`` importing the backend) has no
    ``tui_gateway.server``; the documented "safe from any handler" promise must hold there too."""
    import builtins
    import logging

    real_import = builtins.__import__

    def _no_gateway(name, *args, **kwargs):
        if name == "tui_gateway.server":
            raise ImportError("No module named 'tui_gateway.server'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_gateway)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugin_events"):
        plugin_events.broadcast_plugin_event("rss-reader", "feed.updated")
    assert "plugin.rss-reader.feed.updated" in caplog.text


@pytest.mark.parametrize(
    ("plugin_id", "event", "payload", "exc"),
    [
        ("", "items", None, ValueError),
        ("Bad Id", "items", None, ValueError),
        ("has/slash", "items", None, ValueError),
        ("other.x", "items", None, ValueError),  # a dotted id would spell plugin ``other``'s namespace
        ("ok", "", None, ValueError),
        ("ok", "bad name", None, ValueError),
        ("ok", "../x", None, ValueError),
        ("ok", ".leading", None, ValueError),
        ("ok", "a..b", None, ValueError),
        ("ok", "items", ["not", "a", "dict"], TypeError),
    ],
)
def test_names_that_cannot_form_a_namespaced_event_are_refused_before_emit(monkeypatch, plugin_id, event, payload, exc):
    from tui_gateway import server

    monkeypatch.setattr(server, "_broadcast_global_event", lambda *_a, **_k: pytest.fail("must not emit"))
    with pytest.raises(exc):
        plugin_events.broadcast_plugin_event(plugin_id, event, payload)  # type: ignore[arg-type]


_HOSTED_API = '''
import os
from fastapi import APIRouter
from hermes_cli.plugin_events import broadcast_plugin_event

router = APIRouter()

@router.post("/async-notify")
async def async_notify():
    broadcast_plugin_event("hosted-dash", "config.changed", {"mode": "async", "pid": os.getpid()})
    return {"ok": True, "pid": os.getpid()}

@router.post("/sync-notify")
def sync_notify():
    broadcast_plugin_event("hosted-dash", "config.synced", {"mode": "sync", "pid": os.getpid()})
    return {"ok": True, "pid": os.getpid()}

@router.post("/spoof")
async def spoof():
    broadcast_plugin_event("other-plugin", "config.changed", {"spoofed": True})
    return {"ok": True}

@router.post("/bad-nan")
async def bad_nan():
    try:
        broadcast_plugin_event("hosted-dash", "config.changed", {"x": float("nan")})
    except ValueError:
        return {"error": "ValueError"}
    return {"error": None}
'''


@pytest.mark.platforms("any")  # spawns the plugin host child process
def test_broadcast_from_hosted_plugin_api_route_reaches_parent_gateway_clients(tmp_path, caplog):
    """Regression for #169196: ``broadcast_plugin_event`` inside a ``dashboard/plugin_api.py``
    route running under ``plugins.isolation: host`` must cross the host channel to the parent
    gateway and fan out over its live transports, while refusing spoofed foreign plugin ids."""
    import json
    import logging
    import os
    from types import SimpleNamespace

    from hermes_cli.plugin_host import PluginHost
    from tui_gateway import server

    api_dir = tmp_path / "api"
    api_dir.mkdir()
    (api_dir / "plugin_api.py").write_text(_HOSTED_API, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    host = PluginHost(SimpleNamespace(home_path=home, owner_home=home, _plugins={}))
    peer = _Peer()
    server.register_live_transport(peer)
    try:
        async_resp = host.asgi_request(
            "hosted-dash", str(api_dir), "plugin_api.py", "POST", "/async-notify", "", [], b"",
            authenticated=True,
        )
        sync_resp = host.asgi_request(
            "hosted-dash", str(api_dir), "plugin_api.py", "POST", "/sync-notify", "", [], b"",
            authenticated=True,
        )
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            spoof_resp = host.asgi_request(
                "hosted-dash", str(api_dir), "plugin_api.py", "POST", "/spoof", "", [], b"",
                authenticated=True,
            )
        nan_resp = host.asgi_request(
            "hosted-dash", str(api_dir), "plugin_api.py", "POST", "/bad-nan", "", [], b"",
            authenticated=True,
        )
    finally:
        server.unregister_live_transport(peer)
        host.shutdown()

    assert async_resp["status"] == 200
    assert sync_resp["status"] == 200
    assert spoof_resp["status"] == 200
    assert nan_resp["status"] == 200
    async_body = json.loads(async_resp["body"])
    sync_body = json.loads(sync_resp["body"])
    assert async_body["pid"] != os.getpid()
    assert sync_body["pid"] == async_body["pid"]
    assert json.loads(nan_resp["body"]) == {"error": "ValueError"}

    assert peer.frames == [
        {
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "plugin.hosted-dash.config.changed",
                "session_id": "",
                "payload": {"mode": "async", "pid": async_body["pid"]},
            },
        },
        {
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "plugin.hosted-dash.config.synced",
                "session_id": "",
                "payload": {"mode": "sync", "pid": sync_body["pid"]},
            },
        },
    ]
    assert "other-plugin" in caplog.text


_HOSTED_PLUGIN = '''
import asyncio, os, threading
from hermes_cli.plugin_events import broadcast_plugin_event

CTX, UNLOADED = [], threading.Event()

def _emit_own(params, *, session_id, **kw):
    broadcast_plugin_event(CTX[0].plugin_id, "state.updated", {"pid": os.getpid()})
    return {"pid": os.getpid()}

def _emit_foreign(params, *, session_id, **kw):
    broadcast_plugin_event("foreign-plugin", "state.updated", {})
    return True

def _emit_after_unload(params, *, session_id, **kw):
    ctx = CTX[0]
    async def wait_and_emit():
        await asyncio.get_running_loop().run_in_executor(None, UNLOADED.wait)
        broadcast_plugin_event(ctx.plugin_id, "state.late", {})
    ctx.spawn_task(wait_and_emit())
    return True

def register(ctx):
    CTX.append(ctx)
    ctx.on_unload(UNLOADED.set)
    ctx.register_rpc("broadcast.own", _emit_own)
    ctx.register_rpc("broadcast.foreign", _emit_foreign)
    ctx.register_rpc("broadcast.late", _emit_after_unload)
'''


@pytest.mark.platforms("any")  # spawns the plugin host child process
def test_broadcast_from_hosted_plugin_handler_enforces_live_sender_identity(tmp_path, monkeypatch, caplog):
    """A hosted plugin's ``register(ctx)`` handlers can broadcast under its own id while live,
    while foreign plugin ids and tasks left behind after unload/reload are refused."""
    import logging
    import os
    import sys

    import hermes_yaml as yaml

    from hermes_cli import plugins as plugins_mod
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_dispatch import resolve_plugin_command_result
    from tests.waiting import wait_until
    from tui_gateway import server

    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "hostbcast"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        yaml.safe_dump({"name": "hostbcast", "version": "1.0"}), encoding="utf-8"
    )
    (plugin_dir / "__init__.py").write_text(_HOSTED_PLUGIN, encoding="utf-8")
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["hostbcast"], "isolation": "host"}}),
        encoding="utf-8",
    )
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)

    manager = PluginManager(str(home))
    manager.discover_and_load()
    peer = _Peer()
    server.register_live_transport(peer)
    try:
        assert manager._plugins["hostbcast"].error is None
        own_handler = manager._plugin_rpc_methods["plugin.hostbcast.broadcast.own"]
        foreign_handler = manager._plugin_rpc_methods["plugin.hostbcast.broadcast.foreign"]
        late_handler = manager._plugin_rpc_methods["plugin.hostbcast.broadcast.late"]

        res = resolve_plugin_command_result(own_handler({}, session_id="s1"))
        assert res["pid"] != os.getpid()
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            resolve_plugin_command_result(foreign_handler({}, session_id="s1"))
            resolve_plugin_command_result(late_handler({}, session_id="s1"))
            manager.discover_and_load(force=True)
            wait_until(
                lambda: sum("refused" in r.getMessage() for r in caplog.records) >= 2,
                what="the unloaded plugin's stale broadcast refused",
            )
            own_handler_v2 = manager._plugin_rpc_methods["plugin.hostbcast.broadcast.own"]
            resolve_plugin_command_result(own_handler_v2({}, session_id="s1"))
    finally:
        server.unregister_live_transport(peer)
        manager.unload()
        host = getattr(manager, "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()
        for name in [m for m in sys.modules if m.endswith("hostbcast")]:
            sys.modules.pop(name, None)

    types = [f["params"]["type"] for f in peer.frames]
    assert types == ["plugin.hostbcast.state.updated", "plugin.hostbcast.state.updated"]
    assert "plugin.hostbcast.state.late" not in types
    assert "foreign-plugin" in caplog.text
