"""A gateway launched for a NAMED profile connects its MCP servers before anything else runs, keyed
by bare server name. When the process later starts hosting another profile home (for example the
web server binding the default profile at boot to list Hermes Cloud machines),
``activate_multi_profile_hosting`` makes every later lookup profile-scoped. The servers connected
before the switch must stay reachable from the launch profile's own turns; otherwise its MCP tools
silently drop out of every session."""
from pathlib import Path
import asyncio
import threading
import types

import pytest

import hermes_constants
from tests.waiting import wait_until
from tools.mcp.models import get_runtime_store

_store = get_runtime_store()


@pytest.fixture
def named_launch_profile(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    bot = root / "profiles" / "bot"
    bot.mkdir(parents=True)
    (root / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    (bot / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(bot))       # what `hermes -p bot gateway run` sets
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    return bot


def _connect(name):
    """Startup MCP discovery for one server: adopt it and register its tool."""
    from tools.mcp.handlers import _register_server_tools
    from tools.mcp.manager import _adopt_server
    srv = _server(name)
    _adopt_server(name, srv)
    srv._registered_tool_names = _register_server_tools(name, srv, srv._config)
    return srv


def _server(name, shutdown=None):
    cfg = {"url": "https://mcp.example/" + name}
    tool = types.SimpleNamespace(name="t", description="d", inputSchema={"type": "object", "properties": {}},
                                 annotations=None)
    return types.SimpleNamespace(name=name, session=object(), _config=cfg, _tools=[tool], tool_timeout=30,
                                 initialize_result=None, _registered_tool_names=[], _sampling=None,
                                 _is_recycled_stdio=lambda: False, shutdown=shutdown)


class _WatchedLock:
    """Stands in for the store's keying lock and reports when a second thread has to wait for it."""

    def __init__(self, contended):
        self._lock, self._contended = threading.RLock(), contended

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            self._contended.set()
            self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()


def _forget(name, home):
    from tools.registry import registry
    for key in [k for k in _store.servers if (k[1] if isinstance(k, tuple) else k) == name]:
        _store.servers.pop(key, None)
        _store.scope_keys.pop(key, None)
        _store.tool_scopes.pop(key, None)
    for slot in (None, hermes_constants.hermes_home_key(home)):
        for tool in ("t", "u"):
            registry.deregister(f"mcp__{name}__{tool}", scope=slot)


def test_named_launch_profile_keeps_its_mcp_tools_after_multi_profile_activation(named_launch_profile):
    from gateway.run import _profile_runtime_scope
    from tools.mcp.handlers import _make_check_fn
    from tools.registry import registry
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    _connect("github")
    try:
        check = _make_check_fn("github")
        assert check()
        activate_multi_profile_hosting()                # e.g. the boot-time default-profile bind
        with _profile_runtime_scope(bot):               # a later turn of the launch profile
            assert check(), "the launch profile's MCP server vanished after the switch"
            assert registry.get_entry("mcp__github__t") is not None
    finally:
        _forget("github", bot)


def test_server_connected_after_activation_stays_visible_to_the_launch_profile(named_launch_profile):
    """The other order needs no re-key: discovery under multiplexing keys by the launch home."""
    from gateway.run import _profile_runtime_scope
    from tools.mcp.handlers import _make_check_fn
    from tools.registry import registry
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    activate_multi_profile_hosting()
    try:
        _connect("linear")            # startup discovery, now under multiplexing
        with _profile_runtime_scope(bot):
            assert _make_check_fn("linear")()
            assert registry.get_entry("mcp__linear__t") is not None
    finally:
        _forget("linear", bot)


def test_activation_during_registration_does_not_leave_the_tools_process_global(named_launch_profile, monkeypatch):
    """Discovery adopts a server, then registers its tools under the scope it read once, then records the
    names. An activation landing in between must not leave the tools registered process-global (where any
    profile's turn would resolve them), nor unscoped for the launch profile."""
    from gateway.run import _profile_runtime_scope
    from tools.mcp import manager
    from tools.mcp.handlers import _make_check_fn
    from tools.registry import registry
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    srv = _server("github")

    async def connected(name, config):
        return srv
    monkeypatch.setattr(manager, "_connect_server", connected)
    in_register, release, contended, activated = (threading.Event() for _ in range(4))
    real_register = registry.register

    def held_register(*args, **kwargs):
        in_register.set()
        assert release.wait(30)
        return real_register(*args, **kwargs)
    monkeypatch.setattr(registry, "register", held_register)
    monkeypatch.setattr(_store, "keying", _WatchedLock(contended), raising=False)

    def activate():
        activate_multi_profile_hosting()
        activated.set()
    discovery = threading.Thread(target=asyncio.run, args=(manager._discover_and_register_server("github", srv._config),))
    activation = threading.Thread(target=activate)
    try:
        discovery.start()
        assert in_register.wait(30), "discovery never reached registration"
        activation.start()
        # Either the activation re-keys in the middle of the registration, or it waits for it to finish.
        wait_until(lambda: activated.is_set() or contended.is_set(), timeout=30, what="activation settled")
        release.set()
        discovery.join(30)
        activation.join(30)
        assert activated.is_set() and not discovery.is_alive()
        launch = hermes_constants.hermes_home_key(bot)
        assert registry.snapshot_registration("mcp__github__t", scope=None) is None, \
            "the tool stayed registered process-global after the re-key"
        assert registry.snapshot_registration("mcp__github__t", scope=launch) is not None
        with _profile_runtime_scope(bot):
            assert _make_check_fn("github")()
    finally:
        release.set()
        _forget("github", bot)


def test_reload_shutdown_overlapping_activation_leaves_no_zombie_connection(named_launch_profile):
    """``/reload mcp`` stops every server, awaiting each, then rediscovers. An activation re-keying the
    connections while the shutdown waits must not leave the re-keyed connection behind: rediscovery would
    never replace it."""
    from gateway.run import _profile_runtime_scope
    from tools.mcp import manager
    from tools.mcp.runtime import _ensure_mcp_loop, shutdown_mcp_servers
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    in_shutdown, release = threading.Event(), threading.Event()

    async def held_shutdown():
        in_shutdown.set()
        await asyncio.to_thread(release.wait, 30)
    srv = _server("github", shutdown=held_shutdown)
    from tools.mcp.handlers import _register_server_tools
    manager._adopt_server("github", srv)
    srv._registered_tool_names = _register_server_tools("github", srv, srv._config)
    _ensure_mcp_loop()
    reload = threading.Thread(target=shutdown_mcp_servers)
    try:
        reload.start()
        assert in_shutdown.wait(30), "shutdown never reached the server"
        activate_multi_profile_hosting()          # the re-key lands while the shutdown awaits the server
        release.set()
        reload.join(30)
        assert not reload.is_alive()
        assert not [k for k, live in _store.servers.items() if live is srv], "the re-keyed connection survived"
        with _profile_runtime_scope(bot):
            assert "github" in manager._select_new_servers({"github": srv._config}), \
                "rediscovery does not reconnect the server"
    finally:
        release.set()
        _store.connecting.difference_update({k for k in set(_store.connecting) if "github" in k})
        _forget("github", bot)


def test_reload_shutdown_keeps_a_newer_connection_under_the_rekeyed_key(named_launch_profile):
    """A newer connection registered under the re-keyed key while the shutdown waits is not the one it
    closed: it stays connected and keeps its scope, tool scopes, identities and connecting state."""
    from tools.mcp import manager
    from tools.mcp.handlers import _register_server_tools
    from tools.mcp.runtime import _ensure_mcp_loop, shutdown_mcp_servers
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    in_shutdown, release = threading.Event(), threading.Event()

    async def held_shutdown():
        in_shutdown.set()
        await asyncio.to_thread(release.wait, 30)
    srv = _server("github", shutdown=held_shutdown)
    manager._adopt_server("github", srv)
    srv._registered_tool_names = _register_server_tools("github", srv, srv._config)
    _ensure_mcp_loop()
    launch = hermes_constants.hermes_home_key(bot)
    key = (launch, "github")
    newer = _server("github")
    reload = threading.Thread(target=shutdown_mcp_servers)
    try:
        reload.start()
        assert in_shutdown.wait(30), "shutdown never reached the server"
        activate_multi_profile_hosting()          # moves the closing connection to (launch home, "github")
        with _store.lock:                         # a reconnect replaces it under that key
            _store.servers[key] = newer
            _store.scope_keys[key] = launch
            _store.tool_scopes[key] = {launch}
            _store.adopted_identities[key] = {launch: "identity"}
            _store.connecting.add(key)
        release.set()
        reload.join(30)
        assert not reload.is_alive()
        assert _store.servers.get(key) is newer
        assert _store.scope_keys.get(key) == launch
        assert _store.tool_scopes.get(key) == {launch}
        assert _store.adopted_identities.get(key) == {launch: "identity"}
        assert key in _store.connecting
    finally:
        release.set()
        _store.connecting.difference_update({k for k in set(_store.connecting) if "github" in k})
        for k in [k for k in _store.adopted_identities if "github" in k]:
            _store.adopted_identities.pop(k, None)
        _forget("github", bot)


def test_launch_profile_lookup_during_the_activation_window_finds_its_server(named_launch_profile, monkeypatch):
    """The activation turns multiplexing on, then re-keys. A launch-profile turn landing in between
    already looks the server up under ``(launch home, name)`` while the connection is still keyed by its
    bare name; it must still find the connection (and its check_fn must stay true). Another profile's turn
    in the same window must not reach that bare launch connection."""
    from gateway.run import _profile_runtime_scope
    from tools.mcp import models
    from tools.mcp.handlers import _make_check_fn
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    worker = bot.parent / "worker"
    worker.mkdir()
    (worker / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    srv = _connect("github")
    entered, release = threading.Event(), threading.Event()
    real_rekey = models.rekey_unscoped_connections

    def held_rekey(scope):
        entered.set()
        assert release.wait(30)
        return real_rekey(scope)
    monkeypatch.setattr(models, "rekey_unscoped_connections", held_rekey)
    activation = threading.Thread(target=activate_multi_profile_hosting)
    try:
        activation.start()
        assert entered.wait(30), "activation never reached the re-key"
        with _profile_runtime_scope(bot):           # a launch-profile turn inside the window
            key = models._resolve_server_key("github")
            found = _store.servers.get(key)
            checked = _make_check_fn("github")()
        with _profile_runtime_scope(worker):        # another profile's turn in the same window
            worker_key = models._resolve_server_key("github")
            worker_found = _store.servers.get(worker_key)
            worker_checked = _make_check_fn("github")()
        release.set()
        activation.join(30)
        assert found is srv, f"mid-activation the lookup resolved {key!r}, which names no connection"
        assert checked, "the launch profile's MCP server vanished mid-activation"
        assert worker_found is None and worker_key != "github", "another profile reached the launch connection"
        assert not worker_checked, "another profile's check_fn saw the launch profile's server"
        with _profile_runtime_scope(bot):           # and after the re-key, under the scoped key
            assert _store.servers.get(models._resolve_server_key("github")) is srv
    finally:
        release.set()
        activation.join(30)
        _forget("github", bot)


def _two_tool_server(name):
    """A connected server offering ``t`` and ``u``; its tools list answers the same pair."""
    srv = _server(name)
    srv._tools = [types.SimpleNamespace(name=n, description="d", inputSchema={"type": "object", "properties": {}},
                                        annotations=None) for n in ("t", "u")]
    srv.tool_timeout = 30

    async def list_tools(*args, **kwargs):
        return types.SimpleNamespace(tools=list(srv._tools), nextCursor=None)
    srv.session = types.SimpleNamespace(list_tools=list_tools)
    return srv


def _overlap_with_activation(monkeypatch, sequence):
    """Run *sequence* (which registers tools) on one thread, park it inside its first registration, start the
    activation on another and release. Either the activation re-keys in the middle of the sequence, or it
    waits for the sequence to finish."""
    from tools.registry import registry
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    in_register, release, contended, activated = (threading.Event() for _ in range(4))
    real_register = registry.register

    def held_register(*args, **kwargs):
        in_register.set()
        assert release.wait(30)
        return real_register(*args, **kwargs)
    monkeypatch.setattr(registry, "register", held_register)
    monkeypatch.setattr(_store, "keying", _WatchedLock(contended), raising=False)

    def activate():
        activate_multi_profile_hosting()
        activated.set()
    runner = threading.Thread(target=sequence)
    activation = threading.Thread(target=activate)
    try:
        runner.start()
        assert in_register.wait(30), "the sequence never reached registration"
        activation.start()
        wait_until(lambda: activated.is_set() or contended.is_set(), timeout=30, what="activation settled")
        release.set()
        runner.join(30)
        activation.join(30)
        assert activated.is_set() and not runner.is_alive() and not activation.is_alive()
    finally:
        release.set()


def _assert_tool_scoped_to_launch_profile(bot, tool, worker):
    """The overlap left *tool* registered for the launch profile alone: not process-global, and a worker
    profile neither lists it nor passes its availability check (so cannot run it)."""
    from gateway.run import _profile_runtime_scope
    from tools.mcp.handlers import _make_check_fn
    from tools.registry import registry
    launch = hermes_constants.hermes_home_key(bot)
    assert registry.snapshot_registration(tool, scope=None) is None, f"{tool} stayed registered process-global"
    assert registry.snapshot_registration(tool, scope=launch) is not None
    with _profile_runtime_scope(bot):
        assert _make_check_fn("github")()
        assert registry.get_entry(tool) is not None
    with _profile_runtime_scope(worker):
        assert registry.get_entry(tool) is None, f"a worker profile lists {tool}"
        assert tool not in {d["function"]["name"] for d in registry.get_definitions({tool}, quiet=True)}
        assert not _make_check_fn("github")(), f"a worker profile can run {tool}"


@pytest.fixture
def worker_profile(named_launch_profile):
    worker = named_launch_profile.parent / "worker"
    worker.mkdir()
    (worker / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    return worker


def test_hot_policy_reregistration_overlapping_activation_stays_scoped(named_launch_profile, worker_profile, monkeypatch):
    """A config edit that adds a tool re-registers the live server (``_commit_view_policy_update``) and records
    the new names. An activation landing in between must not leave the added tool process-global."""
    from tools.mcp import manager
    from tools.mcp.handlers import _register_server_tools
    from tools.mcp.runtime import _commit_view_policy_update
    bot = named_launch_profile
    srv = _two_tool_server("github")
    only_t = {**srv._config, "tools": {"include": ["t"]}}
    srv._config = only_t
    manager._adopt_server("github", srv)
    srv._registered_tool_names = _register_server_tools("github", srv, only_t)
    assert srv._registered_tool_names == ["mcp__github__t"]
    both = {"url": only_t["url"]}
    try:
        _overlap_with_activation(monkeypatch, lambda: _commit_view_policy_update("github", "github", srv, both, None))
        _assert_tool_scoped_to_launch_profile(bot, "mcp__github__u", worker_profile)
        assert "mcp__github__u" in srv._registered_tool_names
    finally:
        _forget("github", bot)
        _forget("github", worker_profile)


def test_list_changed_refresh_overlapping_activation_stays_scoped(named_launch_profile, worker_profile, monkeypatch):
    """A ``tools/list_changed`` refresh registers the server's new tools and records them. An activation
    landing in between must not leave a newly listed tool process-global."""
    from tools.mcp import manager
    from tools.mcp.connection import MCPServerTask
    from tools.mcp.handlers import _register_server_tools
    bot = named_launch_profile
    srv = _two_tool_server("github")
    full = srv._tools
    srv._tools = full[:1]
    manager._adopt_server("github", srv)
    srv._registered_tool_names = _register_server_tools("github", srv, srv._config)
    assert srv._registered_tool_names == ["mcp__github__t"]

    async def list_tools(*args, **kwargs):
        return types.SimpleNamespace(tools=list(full), nextCursor=None)
    srv.session = types.SimpleNamespace(list_tools=list_tools)
    srv._refresh_lock, srv._rpc_lock, srv._generation = asyncio.Lock(), asyncio.Lock(), 0
    srv._advertises_tools = lambda: True
    srv._deregister_owned = types.MethodType(MCPServerTask._deregister_owned, srv)
    try:
        _overlap_with_activation(
            monkeypatch, lambda: asyncio.run(MCPServerTask._refresh_tools(srv)))
        _assert_tool_scoped_to_launch_profile(bot, "mcp__github__u", worker_profile)
        assert "mcp__github__u" in srv._registered_tool_names
    finally:
        _forget("github", bot)
        _forget("github", worker_profile)


def test_parked_server_revival_overlapping_activation_stays_scoped(named_launch_profile, worker_profile, monkeypatch):
    """A parked server (tools deregistered, connection still adopted) re-registers its tools when it
    reconnects (``_register_discovered_tools_if_needed``). An activation landing in between must not leave
    them process-global."""
    from tools.mcp import manager
    from tools.mcp.connection import MCPServerTask
    bot = named_launch_profile
    srv = _two_tool_server("github")
    srv._parked_tool_names, srv._ready = {"mcp__github__t", "mcp__github__u"}, threading.Event()
    srv._ready.set()
    manager._adopt_server("github", srv)
    assert not srv._registered_tool_names
    try:
        _overlap_with_activation(
            monkeypatch, lambda: MCPServerTask._register_discovered_tools_if_needed(srv))
        _assert_tool_scoped_to_launch_profile(bot, "mcp__github__t", worker_profile)
        _assert_tool_scoped_to_launch_profile(bot, "mcp__github__u", worker_profile)
        assert sorted(srv._registered_tool_names) == ["mcp__github__t", "mcp__github__u"]
    finally:
        _forget("github", bot)
        _forget("github", worker_profile)


def test_policy_commit_after_a_rekey_uses_the_live_key_and_scope(named_launch_profile, worker_profile):
    """reconcile reads the server's key and scope, then commits; an activation re-key landing in between must not make
    the commit drop a policy-excluded tool from the wrong (bare, process-global) slot and leave it runnable for the
    launch profile."""
    from tools.mcp import manager
    from tools.mcp.handlers import _register_server_tools
    from tools.mcp.runtime import _commit_view_policy_update
    from tools.registry import registry
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
    bot = named_launch_profile
    srv = _two_tool_server("github")
    manager._adopt_server("github", srv)
    srv._registered_tool_names = _register_server_tools("github", srv, srv._config)
    assert sorted(srv._registered_tool_names) == ["mcp__github__t", "mcp__github__u"]
    only_t = {**srv._config, "tools": {"include": ["t"]}}
    try:
        activate_multi_profile_hosting()  # lands after reconcile captured key="github", scope=None
        _commit_view_policy_update("github", "github", srv, only_t, None)
        launch = hermes_constants.hermes_home_key(bot)
        assert registry.snapshot_registration("mcp__github__u", scope=launch) is None, "excluded tool still runnable"
        assert registry.snapshot_registration("mcp__github__t", scope=launch) is not None
        assert srv._registered_tool_names == ["mcp__github__t"]
    finally:
        _forget("github", bot)
        _forget("github", worker_profile)


def test_policy_commit_for_a_server_that_left_the_store_does_nothing(named_launch_profile):
    """A policy commit whose server was shut down or replaced meanwhile registers nothing for it."""
    from tools.mcp.runtime import _commit_view_policy_update
    from tools.registry import registry
    bot = named_launch_profile
    srv = _two_tool_server("github")
    only_t = {**srv._config, "tools": {"include": ["t"]}}
    try:
        assert _commit_view_policy_update("github", "github", srv, only_t, None) is False
        assert srv._registered_tool_names == []
        assert registry.snapshot_registration("mcp__github__t", scope=None) is None
    finally:
        _forget("github", bot)
