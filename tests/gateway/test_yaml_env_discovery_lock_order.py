"""Plugin discovery and a gateway config load never wait for each other.

Adapted from jakerist/hermes-agent ec7c5a399d4a94d2b8464e6650206277d09455f0.

``load_gateway_config`` holds ``YAML_ENV_LOCK`` for the whole load and discovers plugins inside it, so it can
wait for the plugin discovery lock. Code that runs under the discovery lock (a plugin or memory provider that
starts a plugin host, a sweep's secret refresh, a deferred adapter's import) reads the bridged env. When it
waited for the load, the two deadlocked and took the gateway with them (#168172).

Each deadlock test lines both threads up first: the load owns ``YAML_ENV_LOCK`` and the other thread owns the
discovery lock before either asks for its second lock.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import sys
import threading
import time
import types

import pytest

_JOIN_SECONDS = 10.0
_VARS = ("TELEGRAM_ALLOWED_USERS", "TELEGRAM_REQUIRE_MENTION", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS",
         "VAULT_ONLY_KEY")

_REGISTER_PLUGIN = (
    "import sys\n\n"
    "def register(ctx):\n"
    "    sys.modules['_lock_order_gate'].on_register(ctx)\n"
)
_VAULT_PLUGIN = (
    "from agent.secret_sources.base import SECRET_SOURCE_API_VERSION, FetchResult, SecretSource\n\n"
    "class FixtureVault(SecretSource):\n"
    "    name = 'fixturevault'\n"
    "    label = 'Fixture vault'\n"
    "    api_version = SECRET_SOURCE_API_VERSION\n"
    "    shape = 'bulk'\n\n"
    "    def fetch(self, cfg, home_path):\n"
    "        return FetchResult(secrets={'VAULT_ONLY_KEY': 'from-plugin'})\n\n"
    "def register(ctx):\n"
    "    ctx.register_secret_source(FixtureVault())\n"
)


class _Gate(types.ModuleType):
    """Where the two threads meet, reachable from plugin code as ``sys.modules['_lock_order_gate']``."""

    def __init__(self):
        super().__init__("_lock_order_gate")
        self.yaml_held, self.discovery_held = threading.Event(), threading.Event()
        self.on_register = lambda ctx: None

    def under_discovery(self):
        """Called with the discovery lock held: go on once the load owns ``YAML_ENV_LOCK``."""
        self.discovery_held.set()
        assert self.yaml_held.wait(_JOIN_SECONDS), "the config load never started"


def _write_config(home, users="'111'"):
    (home / "config.yaml").write_text(
        f"telegram:\n  allow_from: [{users}]\n  require_mention: true\n"
        # Longer than the join below: a load the deadline abandons must not pass for one that finished.
        "plugins:\n  enabled: [fixture-plugin, fixture-vault]\n  load_timeout_seconds: 60\n"
        "secrets:\n  fixturevault:\n    enabled: true\n",
        encoding="utf-8")


@pytest.fixture
def gate(monkeypatch):
    gate = _Gate()
    monkeypatch.setitem(sys.modules, "_lock_order_gate", gate)
    return gate


@pytest.fixture
def home(tmp_path, monkeypatch, gate):
    """A home with one plugin whose ``register()`` the test supplies and one plugin secret source."""
    import agent.secret_sources.registry as sources
    import gateway.platforms._shared as shared
    from gateway import bridged_env, config_loader
    from hermes_cli import env_loader

    home = tmp_path / "default"
    for name, body in (("fixture-plugin", _REGISTER_PLUGIN), ("fixture-vault", _VAULT_PLUGIN)):
        plugin = home / "plugins" / name
        plugin.mkdir(parents=True)
        (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 0.1.0\n", encoding="utf-8")
        (plugin / "__init__.py").write_text(body, encoding="utf-8")
    _write_config(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in _VARS:  # setenv first so teardown also removes what the loader bridges in
        for name in (var, f"HERMES_BRIDGED_{var}"):
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)
    monkeypatch.setattr(config_loader, "_BRIDGED_ALLOW_ALL_USERS", False)
    # A regression leaves its threads deadlocked: they must not keep the lock from the next test.
    lock = threading.RLock()
    monkeypatch.setattr(bridged_env, "YAML_ENV_LOCK", lock)
    monkeypatch.setattr(shared, "_YAML_ENV_LOCK", lock)
    sources._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    yield home
    sources._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()


class _Threads:
    """Named daemon threads (a regression deadlocks them: never block exit) and what each returned."""

    def __init__(self):
        self.results, self.threads = {}, []

    def start(self, name, target):
        def run():
            try:
                self.results[name] = target()
            except BaseException as exc:
                self.results[name] = exc
        self.threads.append(threading.Thread(target=run, name=name, daemon=True))
        self.threads[-1].start()

    def join(self):
        for thread in self.threads:
            thread.join(_JOIN_SECONDS)
        stuck = [t.name for t in self.threads if t.is_alive()]
        assert not stuck, f"deadlocked: {stuck}"
        failed = {name: r for name, r in self.results.items() if isinstance(r, BaseException)}
        assert not failed
        return self.results


@pytest.fixture
def threads():
    from hermes_cli import plugins
    threads = _Threads()
    yield threads
    if any(thread.is_alive() for thread in threads.threads):
        # Deadlocked for good, with a manager's discovery lock: resetting that manager would hang the next test.
        plugins._plugin_managers_by_home.clear()
        plugins._plugin_manager = None


@pytest.fixture
def config_load(gate, threads, monkeypatch):
    """Start a real ``load_gateway_config`` that owns ``YAML_ENV_LOCK`` and then waits for the other thread to
    own the discovery lock, before it goes on to discover plugins or, ``at_adapters``, to import the deferred
    adapters it needs."""
    from gateway import config_loader
    from gateway.config import load_gateway_config
    from gateway.platform_registry import platform_registry

    def start(at_adapters=False):
        owner, name = (platform_registry, "configured_load") if at_adapters else (config_loader, "read_yaml_layers")
        step = getattr(owner, name)

        def gated(*args, **kwargs):
            if threading.current_thread().name == "config load" and not gate.yaml_held.is_set():
                gate.yaml_held.set()
                assert gate.discovery_held.wait(_JOIN_SECONDS), "nothing took the discovery lock"
            return step(*args, **kwargs)

        monkeypatch.setattr(owner, name, gated)
        threads.start("config load", load_gateway_config)

    return start


def _allowed(config):
    from gateway.config import Platform
    return config.platforms[Platform.TELEGRAM].extra.get("allow_from")


def _start_host(home):
    """What a plugin host's launcher does before it starts the child (``PluginHost._launcher``)."""
    from tui_gateway.launch_profile_policy import launch_secret_scope
    return launch_secret_scope(home)


def _manager():
    from hermes_cli.plugins import get_plugin_manager
    return get_plugin_manager()


def test_a_memory_provider_starting_a_host_does_not_wait_for_a_config_load(home, gate, threads, config_load):
    """The incident: a turn builds its agent while a cron job loads the gateway config."""
    from plugins.memory import _ProviderCollector
    _manager().discover_and_load()  # boot

    def register(_ctx):
        gate.under_discovery()
        _start_host(home)

    threads.start("memory provider", lambda: _ProviderCollector("isolated-memory").collect(register))
    config_load()
    assert _allowed(threads.join()["config load"]) == ["111"]
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"


def test_a_plugin_starting_a_host_during_the_boot_sweep_does_not_wait_for_a_config_load(
        home, gate, threads, config_load):
    """Startup: the first sweep's plugin load worker starts a host while its parent holds the discovery lock."""
    def on_register(_ctx):
        gate.under_discovery()
        _start_host(home)

    gate.on_register = on_register
    threads.start("boot sweep", lambda: _manager().discover_and_load())
    # Start the writer at registration, not during unrelated cold-start imports.
    assert gate.discovery_held.wait(_JOIN_SECONDS)
    config_load()
    assert _allowed(threads.join()["config load"]) == ["111"]
    plugin = _manager()._plugins["fixture-plugin"]
    assert (plugin.enabled, plugin.error) == (True, None)


@pytest.mark.platforms("posix")  # the host is a real child process
def test_a_config_load_that_starts_a_real_plugin_host_does_not_wait_for_itself(home):
    """One thread is enough: the load holds ``YAML_ENV_LOCK`` and joins the plugin's load worker. That worker
    builds the host's base context in an empty ``contextvars.Context``, which hides the load scope from it."""
    from agent import secret_scope
    from gateway.config import load_gateway_config
    plugin = home / "plugins" / "hosted"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("name: hosted\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "telegram:\n  allow_from: ['111']\n"
        "plugins:\n  enabled: [hosted]\n  isolation: host\n  load_timeout_seconds: 30\n", encoding="utf-8")
    was_active = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    try:
        config = load_gateway_config(strict=True)
        loaded = _manager()._plugins["hosted"]
        assert (loaded.enabled, loaded.error) == (True, None)
        assert _manager()._running_plugin_host() is not None, "the plugin did not load through a host"
        assert _allowed(config) == ["111"]
    finally:
        host = getattr(_manager(), "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()
        secret_scope.set_multiplex_active(was_active)


@pytest.mark.parametrize("sweep", ["boot", "forced reload", "plugin install"])
def test_a_sweeps_secret_refresh_does_not_wait_for_a_config_load(home, gate, threads, config_load, monkeypatch, sweep):
    """A cron fire's discovery re-applies plugin secret sources and rebuilds the fire's secret scope. An install
    holds the discovery lock around the whole forced sweep, so releasing it inside the sweep is not enough."""
    from cron.scheduler import _fire_secret_scope
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.plugins_activation import load_and_go_live
    manager = _manager()
    if sweep != "boot":
        manager.discover_and_load()
    refresh = manager._refresh_secret_sources_after_discovery

    def gated_refresh():
        gate.under_discovery()
        refresh()

    monkeypatch.setattr(manager, "_refresh_secret_sources_after_discovery", gated_refresh)
    run = {"boot": discover_plugins, "forced reload": lambda: discover_plugins(force=True),
           "plugin install": lambda: load_and_go_live("fixture-plugin")}[sweep]

    def fire():
        from agent.secret_scope import current_secret_scope
        with _fire_secret_scope():
            run()
            return dict(current_secret_scope())

    threads.start("cron fire", fire)
    # Scope construction is an ordinary reader. Pause the writer only after
    # discovery owns its lock and is about to refresh the scope.
    assert gate.discovery_held.wait(_JOIN_SECONDS)
    config_load()
    results = threads.join()
    assert _allowed(results["config load"]) == ["111"]
    assert results["cron fire"]["VAULT_ONLY_KEY"] == "from-plugin"


def test_a_deferred_adapter_starting_a_host_does_not_wait_for_the_config_load_that_wants_it(
        home, gate, threads, config_load):
    """The load waits for another thread's import of a platform it configures. That thread holds the discovery
    lock, and its adapter reads the bridged env."""
    from gateway.platform_registry import platform_registry
    manager = _manager()
    manager.discover_and_load()
    name = "telegram"
    scope = manager.scope_key
    entry, loader = platform_registry.snapshot_registration(name, scope=scope)
    assert entry is None and loader is not None, "telegram is expected to be deferred at boot"

    def gated_loader():
        with manager._discovery_lock:
            gate.under_discovery()
            _start_host(home)
            loader()

    platform_registry.register_deferred(name, gated_loader, scope=scope)
    config_load(at_adapters=True)
    assert gate.yaml_held.wait(_JOIN_SECONDS)
    threads.start("adapter import", lambda: platform_registry.get(name))
    results = threads.join()
    assert results["adapter import"].name == name
    assert _allowed(results["config load"]) == ["111"]
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"


def test_a_config_load_inside_register_does_not_wait_for_another_load(home, gate, threads, config_load):
    """A provider that loads the gateway config itself gets the same settings and leaves the env to the load in
    progress."""
    from gateway.config import load_gateway_config
    from plugins.memory import _ProviderCollector
    _manager().discover_and_load()
    seen = {}

    def register(_ctx):
        gate.under_discovery()
        seen["config"] = load_gateway_config()
        seen["bridged"] = "TELEGRAM_ALLOWED_USERS" in os.environ

    threads.start("memory provider", lambda: _ProviderCollector("isolated-memory").collect(register))
    config_load()
    assert _allowed(threads.join()["config load"]) == ["111"]
    assert _allowed(seen["config"]) == ["111"]
    assert seen["bridged"] is False
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"


def test_direct_yaml_layer_in_provider_does_not_reacquire_the_writer_lock(home, gate, threads, config_load):
    """The direct layer entry has no outer transaction to set the read-only flag for it."""
    from gateway.config_loader import load_yaml_layer
    from plugins.memory import _ProviderCollector

    _manager().discover_and_load()

    def register(_ctx):
        gate.under_discovery()
        data = {}
        load_yaml_layer(home, data)
        assert "telegram" in data["platforms"]
        assert "TELEGRAM_ALLOWED_USERS" not in os.environ

    threads.start("memory provider", lambda: _ProviderCollector("isolated-memory").collect(register))
    config_load()
    assert _allowed(threads.join()["config load"]) == ["111"]
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"


def test_scope_does_not_mix_old_lists_with_a_later_grant(home, monkeypatch):
    """A publication between the bridge read and secret resolution cannot add a grant."""
    from gateway import config_loader
    from gateway.config import load_gateway_config
    from hermes_cli import secret_snapshot

    load_gateway_config()
    build = secret_snapshot.build_profile_secret_snapshot

    def publish_then_build(*args, **kwargs):
        monkeypatch.setattr(config_loader, "_BRIDGED_ALLOW_ALL_USERS", True)
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
        return build(*args, **kwargs)

    monkeypatch.setattr(secret_snapshot, "build_profile_secret_snapshot", publish_then_build)
    scope = _start_host(home)
    assert scope["TELEGRAM_ALLOWED_USERS"] == "111"
    assert "GATEWAY_ALLOW_ALL_USERS" not in scope


def test_a_config_load_inside_register_does_not_wait_for_an_adapter_another_load_wants(
        home, gate, threads, config_load):
    """The other load is past discovery and needs a deferred adapter, whose import needs the discovery lock."""
    from gateway.config import load_gateway_config
    from gateway.platform_registry import platform_registry
    from plugins.memory import _ProviderCollector
    _manager().discover_and_load()
    seen = {}

    def register(_ctx):
        gate.under_discovery()
        deadline = time.monotonic() + 1  # let the other load announce its import, if it does so without the lock
        while not platform_registry._inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        seen["config"] = load_gateway_config()

    config_load(at_adapters=True)
    assert gate.yaml_held.wait(_JOIN_SECONDS)
    threads.start("memory provider", lambda: _ProviderCollector("isolated-memory").collect(register))
    assert _allowed(threads.join()["config load"]) == ["111"]
    assert _allowed(seen["config"]) == ["111"]
    assert platform_registry.get("telegram").name == "telegram"
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"


def test_a_config_load_inside_register_bridges_when_no_other_load_runs(home):
    from gateway.config import load_gateway_config
    from plugins.memory import _ProviderCollector
    _manager().discover_and_load()
    _ProviderCollector("isolated-memory").collect(lambda _ctx: load_gateway_config())
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"


def _follow_during_a_load(threads, monkeypatch, *, hold, under=contextlib.nullcontext(), context=None):
    """``follow_bridged_env`` from another thread, which holds *under* and runs in *context*, while a load has
    written one of its two bridged values; the load goes on after *hold* seconds. Returns the reader's
    (allowed users, require mention)."""
    from gateway import config_loader
    from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX, follow_bridged_env
    from gateway.config import load_gateway_config
    from gateway.platforms._shared import yaml_env_setter
    bridge = config_loader.apply_plugin_yaml_hooks
    half_written, scope = threading.Event(), {}
    for name in ("TELEGRAM_ALLOWED_USERS", "TELEGRAM_REQUIRE_MENTION"):
        for key in (name, BRIDGED_ENV_MARKER_PREFIX + name):
            scope[key] = os.environ[key]

    def gated_bridge(*args, **kwargs):
        yaml_env_setter()("TELEGRAM_ALLOWED_USERS", ["222"])
        half_written.set()
        threading.Event().wait(hold)  # health: allow HX013 -- the delay IS the behaviour under test (a slow load)
        return bridge(*args, **kwargs)

    monkeypatch.setattr(config_loader, "apply_plugin_yaml_hooks", gated_bridge)
    threads.start("config load", load_gateway_config)
    assert half_written.wait(_JOIN_SECONDS)

    def read():
        with under:
            (context or contextvars.copy_context()).run(follow_bridged_env, scope)

    threads.start("reader", read)
    threads.join()
    return scope["TELEGRAM_ALLOWED_USERS"], scope["TELEGRAM_REQUIRE_MENTION"]


@pytest.fixture
def edited(home):
    """The lists are bridged, then config.yaml changes both."""
    from gateway.config import load_gateway_config
    load_gateway_config()
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"
    config = home / "config.yaml"
    text = config.read_text(encoding="utf-8").replace("'111'", "'222'").replace(
        "require_mention: true", "require_mention: false")
    config.write_text(text, encoding="utf-8")


def test_a_reader_under_discovery_never_sees_half_of_a_load(edited, threads, monkeypatch):
    seen = _follow_during_a_load(threads, monkeypatch, hold=1.5, under=_manager()._discovery_lock)
    assert seen in {("111", "true"), ("222", "false")}
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "222"


def test_a_reader_under_discovery_sees_an_operator_change_made_during_the_load(home, threads, monkeypatch):
    """Only the load's own writes are held back: a list narrowed outside config.yaml applies at once."""
    from gateway.bridged_env import read_bridge_state
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction
    from hermes_cli.plugins_loader import DiscoveryLock
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "111,999")
    ready, release = threading.Event(), threading.Event()

    def writer():
        with yaml_env_transaction():
            yaml_env_setter()("TELEGRAM_ALLOWED_USERS", ["222"])
            ready.set()
            assert release.wait(_JOIN_SECONDS)

    threads.start("writer", writer)
    try:
        assert ready.wait(_JOIN_SECONDS)
        monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "111")
        with DiscoveryLock():
            env, _grant = read_bridge_state()
        assert env.get("GATEWAY_ALLOWED_USERS") == "111"
        assert "TELEGRAM_ALLOWED_USERS" not in env
    finally:
        release.set()
    threads.join()


def test_the_committed_view_does_not_print_the_environment(home, monkeypatch):
    from gateway import bridged_env
    monkeypatch.setenv("VAULT_ONLY_KEY", "not-for-logs")
    with bridged_env.committed_env_read_view() as env:
        assert env["VAULT_ONLY_KEY"] == "not-for-logs"
        assert "not-for-logs" not in repr(bridged_env._current_view())


@contextlib.contextmanager
def _timed_out_load(monkeypatch):
    """The context ``register()`` copied in a load the deadline gave up on, while its worker is still running."""
    from hermes_cli import plugins_loader
    from hermes_cli.plugins import PluginContext, PluginManifest

    release, workers, saved = threading.Event(), [], []

    def register():
        workers.append(threading.current_thread())
        saved.append(contextvars.copy_context())
        release.wait(_JOIN_SECONDS * 2)

    manager = _manager()
    try:
        with monkeypatch.context() as patch, manager._discovery_lock:
            patch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 2)
            with pytest.raises(plugins_loader.PluginLoadTimeout):
                plugins_loader.run_with_load_deadline("slow", PluginContext(PluginManifest(name="slow"), manager),
                                                      register)
        yield saved[0]
    finally:
        release.set()
        if workers:
            workers[0].join(_JOIN_SECONDS)


@pytest.mark.parametrize("timed_out", [False, True], ids=["own context", "context of a timed-out load"])
def test_any_other_reader_waits_out_a_slow_load(edited, threads, monkeypatch, timed_out):
    """A user removed from config.yaml is gone from the next scope."""
    with _timed_out_load(monkeypatch) if timed_out else contextlib.nullcontext() as context:
        assert _follow_during_a_load(threads, monkeypatch, hold=1.0, context=context) == ("222", "false")


def test_a_scope_built_during_a_load_that_fails_does_not_keep_its_allow_all_grant(edited, home, threads, monkeypatch):
    from gateway import config
    with (home / "config.yaml").open("a", encoding="utf-8") as f:
        f.write("allow_all_users: true\n")
    granted = threading.Event()

    def fail_later(_config):
        assert os.environ["GATEWAY_ALLOW_ALL_USERS"] == "true"
        granted.set()
        threading.Event().wait(1.5)  # health: allow HX013 -- the delay IS the behaviour under test (a slow load)
        raise ZeroDivisionError

    def load():
        with contextlib.suppress(ZeroDivisionError):
            config.load_gateway_config()

    def read():
        with _manager()._discovery_lock:
            return _start_host(home)

    monkeypatch.setattr(config, "_validate_gateway_config", fail_later)
    threads.start("config load", load)
    assert granted.wait(_JOIN_SECONDS)
    threads.start("reader", read)
    scope = threads.join()["reader"]
    assert "GATEWAY_ALLOW_ALL_USERS" not in scope and "GATEWAY_ALLOW_ALL_USERS" not in os.environ
    assert scope["TELEGRAM_ALLOWED_USERS"] == "111"


def test_a_failed_load_leaves_no_trace_for_later_readers(edited, monkeypatch):
    from gateway import bridged_env, config
    monkeypatch.setattr(config, "_validate_gateway_config", lambda _config: 1 / 0)
    with contextlib.suppress(ZeroDivisionError):
        config.load_gateway_config()
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"
    assert getattr(bridged_env, "_pre_load_env", None) is None  # or readers would go on using it


def test_a_load_that_cannot_start_leaves_no_trace_on_its_thread(home, monkeypatch):
    """Its thread's next load would pass for a nested one and publish nothing for readers to fall back on."""
    from gateway import config_loader
    from gateway.config import load_gateway_config
    from gateway.platforms import _shared
    with monkeypatch.context() as patch, contextlib.suppress(ZeroDivisionError):
        patch.setattr(config_loader, "bridged_allow_all_users", lambda: 1 / 0)
        load_gateway_config()
    assert getattr(_shared._YAML_ENV_LOAD, "current", None) is None
    load_gateway_config()
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"


def test_a_reader_works_while_the_plugin_loader_is_still_being_imported(home, monkeypatch):
    """Another thread's first import has put the module in ``sys.modules`` but has not defined its discovery check yet."""
    from gateway.config import load_gateway_config
    from tui_gateway.launch_profile_policy import launch_secret_scope
    load_gateway_config()
    monkeypatch.setitem(sys.modules, "hermes_cli.plugins_loader", types.ModuleType("hermes_cli.plugins_loader"))
    assert launch_secret_scope(home)["TELEGRAM_ALLOWED_USERS"] == "111"


def test_a_broken_config_read_inside_register_does_not_wait_for_another_load(home, gate, threads, config_load):
    """The nested read fails and aborts its refresh; it has none of its own, so it must not wait to abort it."""
    from gateway.config import load_gateway_config
    from plugins.memory import _ProviderCollector
    _manager().discover_and_load()
    load_gateway_config()

    # Publish the malformed file before the barrier. A concurrent truncate can
    # otherwise look like a valid empty file and legitimately retract the list.
    (home / "config.yaml").write_text("telegram: [unclosed\n", encoding="utf-8")

    def register(_ctx):
        gate.under_discovery()
        load_gateway_config()

    threads.start("memory provider", lambda: _ProviderCollector("isolated-memory").collect(register))
    config_load()
    threads.join()
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "111"  # a broken file retracts nothing


def test_writer_drops_the_committed_grant_while_revoking_it(home):
    """A restart inside a reload must not reclassify a YAML grant as operator-set."""
    from gateway import config_loader
    from gateway.bridged_env import committed_process_env
    from gateway.platforms._shared import yaml_env_transaction

    key = "GATEWAY_ALLOW_ALL_USERS"
    with yaml_env_transaction():
        config_loader.bridge_core_env_settings({"allow_all_users": True}, {})
    with yaml_env_transaction():
        config_loader.bridge_core_env_settings({"allow_all_users": False}, {})
        assert os.getenv(key) is None
        child = {key: committed_process_env()[key]}
        assert child[key] == "true"
        assert key not in config_loader.drop_bridged_env(child)
    assert committed_process_env().get(key) is None


def test_a_child_env_never_carries_an_allow_all_grant_from_a_load_in_progress(home, threads, monkeypatch):
    from gateway import config
    from gateway.config_loader import drop_bridged_env
    config.load_gateway_config()
    with (home / "config.yaml").open("a", encoding="utf-8") as f:
        f.write("allow_all_users: true\n")
    granted, done = threading.Event(), threading.Event()

    def fail_later(_config):
        granted.set()
        done.wait(_JOIN_SECONDS)
        raise ZeroDivisionError

    def load():
        with contextlib.suppress(ZeroDivisionError):
            config.load_gateway_config()

    monkeypatch.setattr(config, "_validate_gateway_config", fail_later)
    threads.start("config load", load)
    assert granted.wait(_JOIN_SECONDS)
    try:
        assert os.environ["GATEWAY_ALLOW_ALL_USERS"] == "true"
        copied = dict(os.environ)
        child = drop_bridged_env(copied.copy())
    finally:
        done.set()
    threads.join()
    assert "GATEWAY_ALLOW_ALL_USERS" not in drop_bridged_env(copied)
    assert "GATEWAY_ALLOW_ALL_USERS" not in child


@pytest.fixture
def first_capture(home, monkeypatch):
    from tui_gateway import launch_profile_policy as policy

    monkeypatch.setattr(policy, "_snapshot", None)
    monkeypatch.setattr(policy, "_snapshot_dotenv_record", {})
    monkeypatch.setattr(policy, "_snapshot_dotenv_names", frozenset())
    monkeypatch.setattr(policy, "_source_writes", {})
    return policy.capture_launch_env


def test_first_capture_does_not_freeze_a_half_written_value(first_capture, threads, monkeypatch):
    from gateway.platforms import _shared

    name = "TELEGRAM_ALLOWED_USERS"
    digest = _shared.bridged_env_digest
    captured = {}

    def between_writes(value):
        if value == "222" and os.getenv(name) == value:
            threads.start("activation", first_capture)
            captured.update(threads.join()["activation"])
        return digest(value)

    monkeypatch.setattr(_shared, "bridged_env_digest", between_writes)
    with pytest.raises(ValueError, match="rollback"), _shared.yaml_env_transaction():
        _shared.yaml_env_setter()(name, "222")
        raise ValueError("rollback")
    assert captured and name not in captured
    assert name not in first_capture()


def test_first_capture_revalidates_after_a_concurrent_rewrite(first_capture, monkeypatch, threads):
    from gateway.platforms import _shared
    from hermes_cli import env_loader

    name = "TELEGRAM_ALLOWED_USERS"
    _shared.yaml_env_setter()(name, "111")
    record = env_loader.dotenv_publication_record

    def change_before_publication():
        monkeypatch.setattr(env_loader, "dotenv_publication_record", record)
        threads.start("rewrite", lambda: _shared.replace_bridged_env(name, "222"))
        threads.join()
        return record()

    monkeypatch.setattr(env_loader, "dotenv_publication_record", change_before_publication)
    captured = first_capture()
    assert captured[name] == "222"
    assert captured[_shared.bridged_env_marker(name)] == _shared.bridged_env_digest("222")


def test_failed_first_capture_publishes_nothing(first_capture, monkeypatch):
    from hermes_cli import env_loader

    def fail():
        raise ValueError("metadata unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(env_loader, "dotenv_publication_record", fail)
        with pytest.raises(ValueError, match="metadata unavailable"):
            first_capture()
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "333")
    assert first_capture()["TELEGRAM_ALLOWED_USERS"] == "333"


def test_retiring_discovery_reader_keeps_the_committed_view(home, threads, monkeypatch):
    """A manager leaves the cache before finalize can acquire its discovery lock."""
    from gateway.bridged_env import read_bridge_state, under_plugin_discovery
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction
    from hermes_cli import plugins

    manager = _manager()
    lock = manager._discovery_lock
    held, retiring, read = threading.Event(), threading.Event(), threading.Event()
    finalize = manager.finalize

    def signal_retirement():
        retiring.set()
        finalize()

    def reader():
        with lock:
            with lock:
                held.set()
                assert retiring.wait(_JOIN_SECONDS)
            value = read_bridge_state()[0]["TELEGRAM_ALLOWED_USERS"]
            read.set()
        return value, under_plugin_discovery()

    monkeypatch.setattr(manager, "finalize", signal_retirement)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111")
    with yaml_env_transaction():
        yaml_env_setter()("TELEGRAM_ALLOWED_USERS", "222")
        threads.start("reader", reader)
        assert held.wait(_JOIN_SECONDS)
        assert not lock.acquire(blocking=False)
        assert not under_plugin_discovery()
        threads.start("retire", lambda: plugins._drop_plugin_manager(manager.scope_key))
        assert retiring.wait(_JOIN_SECONDS)
        completed = read.wait(3)
    results = threads.join()
    assert completed, "discovery waited for the YAML writer after its manager left the cache"
    assert results["reader"] == ("111", False)
    assert read_bridge_state()[0]["TELEGRAM_ALLOWED_USERS"] == "222"


def test_bridge_snapshots_tolerate_a_key_removed_during_copy(home, monkeypatch):
    """An unrelated environment writer can retract a key after enumeration."""
    from gateway.bridged_env import prepare_launch_env, read_bridge_state
    from gateway.platforms._shared import yaml_env_transaction

    original = type(os.environ).__getitem__

    def disappearing(env, key):
        if key == "VANISHING_BRIDGE_TEST_KEY":
            raise KeyError(key)
        return original(env, key)

    monkeypatch.setenv("VANISHING_BRIDGE_TEST_KEY", "temporary")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111")
    monkeypatch.setattr(type(os.environ), "__getitem__", disappearing)
    with yaml_env_transaction():
        for snapshot in (read_bridge_state()[0], prepare_launch_env()[1]):
            assert "VANISHING_BRIDGE_TEST_KEY" not in snapshot
            assert snapshot["TELEGRAM_ALLOWED_USERS"] == "111"


def _setup_webhook_home(home, monkeypatch, port="8101"):
    from gateway.platforms._shared import yaml_env_setter

    with (home / "config.yaml").open("a", encoding="utf-8") as f:
        f.write(f"platforms:\n  webhook:\n    enabled: true\n    port: {port}\n")
    for var in ("WEBHOOK_PORT", "WEBHOOK_SECRET", "WEBHOOK_ENABLED"):
        for name in (var, f"HERMES_BRIDGED_{var}"):
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)
    yaml_env_setter()("WEBHOOK_PORT", port)


def test_discovery_config_load_does_not_observe_uncommitted_bridged_writes_on_rollback(home, threads, monkeypatch):
    """A nonblocking discovery-thread config load sees the committed bridge view, not uncommitted writes that roll back."""
    from gateway.bridged_env import read_bridge_state
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    _manager().discover_and_load()
    written, release = threading.Event(), threading.Event()

    def writer():
        with contextlib.suppress(RuntimeError), yaml_env_transaction():
            yaml_env_setter()("WEBHOOK_PORT", "8102")
            written.set()
            assert release.wait(_JOIN_SECONDS)
            raise RuntimeError("rollback")

    def reader():
        with _manager()._discovery_lock:
            bridge_env, _grant = read_bridge_state()
            cfg = load_gateway_config(strict=True)
            return bridge_env.get("WEBHOOK_PORT"), cfg.platforms[Platform.WEBHOOK].extra.get("port")

    threads.start("writer", writer)
    assert written.wait(_JOIN_SECONDS)
    try:
        threads.start("reader", reader)
        threads.threads[-1].join(_JOIN_SECONDS)
        assert not threads.threads[-1].is_alive(), "reader deadlocked"
    finally:
        release.set()
    results = threads.join()
    assert results["reader"] == ("8101", 8101)
    assert os.environ["WEBHOOK_PORT"] == "8101"


def test_discovery_config_load_sees_committed_bridged_write_after_commit(home, threads, monkeypatch):
    """Control: once the writer commits and releases the lock, subsequent loads see the committed port."""
    from gateway.bridged_env import read_bridge_state
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms._shared import bridge_env_only, yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")

    def writer():
        with yaml_env_transaction():
            yaml_env_setter()("WEBHOOK_PORT", "8102")

    threads.start("writer", writer)
    threads.join()
    assert os.environ["WEBHOOK_PORT"] == "8102"
    assert read_bridge_state()[0]["WEBHOOK_PORT"] == "8102"
    # Keep the synthetic WEBHOOK_PORT bridge write from being retracted by a subsequent non-plugin load.
    with bridge_env_only(lambda name: name != "WEBHOOK_PORT"):
        cfg = load_gateway_config(strict=True)
    assert cfg.platforms[Platform.WEBHOOK].extra.get("port") == 8102


def test_committed_read_view_preserves_unrelated_env_respects_secret_scope_and_cleans_up(home, threads, monkeypatch):
    """The nonblocking read view restores only bridged keys: unrelated env updates survive, secret scope still
    wins, and nested transactions / exception exits leave no leaked thread-local view."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from gateway.config import Platform, _getenv, load_gateway_config
    from gateway.platforms._shared import bridge_env_skipped, yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    _manager().discover_and_load()
    written, release = threading.Event(), threading.Event()

    def writer():
        with contextlib.suppress(RuntimeError), yaml_env_transaction():
            yaml_env_setter()("WEBHOOK_PORT", "8102")
            written.set()
            assert release.wait(_JOIN_SECONDS)
            raise RuntimeError("rollback")

    def reader():
        with _manager()._discovery_lock:
            unscoped = load_gateway_config(strict=True)
            token = set_secret_scope({"WEBHOOK_PORT": "8199", "WEBHOOK_SECRET": "scoped-secret"})
            try:
                scoped = load_gateway_config(strict=True)
            finally:
                reset_secret_scope(token)
            with pytest.raises(RuntimeError, match="nested-boom"):
                with yaml_env_transaction():
                    with yaml_env_transaction():
                        raise RuntimeError("nested-boom")
            leaked_skip = bridge_env_skipped()
            after_exit_port = _getenv("WEBHOOK_PORT")
            return (
                unscoped.platforms[Platform.WEBHOOK].extra.get("port"),
                unscoped.platforms[Platform.WEBHOOK].extra.get("secret"),
                scoped.platforms[Platform.WEBHOOK].extra.get("port"),
                scoped.platforms[Platform.WEBHOOK].extra.get("secret"),
                leaked_skip,
                after_exit_port,
            )

    threads.start("writer", writer)
    assert written.wait(_JOIN_SECONDS)
    monkeypatch.setenv("WEBHOOK_SECRET", "fresh-operator-secret")
    try:
        threads.start("reader", reader)
        threads.threads[-1].join(_JOIN_SECONDS)
        assert not threads.threads[-1].is_alive(), "reader deadlocked"
    finally:
        release.set()
    results = threads.join()
    assert results["reader"] == (8101, "fresh-operator-secret", 8199, "scoped-secret", False, "8102")
    assert os.environ["WEBHOOK_PORT"] == "8101"


def test_single_profile_bound_secret_scope_fallback_uses_committed_read_view(home, threads, monkeypatch):
    """In single-profile mode, a bound empty/partial secret scope misses into process env; during a
    nonblocking discovery load that fallback must read the committed read view, not uncommitted writes."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms._shared import get_scoped_secret, yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    _manager().discover_and_load()
    written, release = threading.Event(), threading.Event()

    def writer():
        with contextlib.suppress(RuntimeError), yaml_env_transaction():
            yaml_env_setter()("WEBHOOK_PORT", "8102")
            written.set()
            assert release.wait(_JOIN_SECONDS)
            raise RuntimeError("rollback")

    def reader():
        with _manager()._discovery_lock:
            token = set_secret_scope({"WEBHOOK_SECRET": "explicit-scope-secret"})
            try:
                cfg = load_gateway_config(strict=True)
                with yaml_env_transaction():
                    scoped_port = get_scoped_secret("WEBHOOK_PORT")
                    scoped_secret = get_scoped_secret("WEBHOOK_SECRET")
            finally:
                reset_secret_scope(token)
            return (
                cfg.platforms[Platform.WEBHOOK].extra.get("port"),
                cfg.platforms[Platform.WEBHOOK].extra.get("secret"),
                scoped_port,
                scoped_secret,
            )

    threads.start("writer", writer)
    assert written.wait(_JOIN_SECONDS)
    try:
        threads.start("reader", reader)
        threads.threads[-1].join(_JOIN_SECONDS)
        assert not threads.threads[-1].is_alive(), "reader deadlocked"
    finally:
        release.set()
    results = threads.join()
    assert results["reader"] == (8101, "explicit-scope-secret", "8101", "explicit-scope-secret")
    assert os.environ["WEBHOOK_PORT"] == "8101"


def test_yaml_fallback_strict_false_uses_committed_read_view_and_cleans_up(home, threads, monkeypatch):
    """When config.yaml is malformed under strict=False, legacy_only() calls abort_yaml_env_refresh();
    a discovery-locked reader must not deadlock, must observe the committed env baseline rather than
    uncommitted bridged writes, and must clean up its thread-local read view afterward."""
    from gateway import bridged_env
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    _manager().discover_and_load()
    (home / "gateway.json").write_text(
        json.dumps({"platforms": {"webhook": {"enabled": True}}}),
        encoding="utf-8",
    )
    (home / "config.yaml").write_text("platforms: [unclosed\n", encoding="utf-8")
    written, release = threading.Event(), threading.Event()

    def writer():
        with contextlib.suppress(RuntimeError), yaml_env_transaction():
            yaml_env_setter()("WEBHOOK_PORT", "8102")
            written.set()
            assert release.wait(_JOIN_SECONDS)
            raise RuntimeError("rollback")

    def reader():
        with _manager()._discovery_lock:
            cfg = load_gateway_config(strict=False)
            return (
                cfg.platforms[Platform.WEBHOOK].extra.get("port"),
                bridged_env.current_committed_env(),
                hasattr(bridged_env._READ_VIEW, "env"),
            )

    threads.start("writer", writer)
    assert written.wait(_JOIN_SECONDS)
    try:
        threads.start("reader", reader)
        threads.threads[-1].join(_JOIN_SECONDS)
        assert not threads.threads[-1].is_alive(), "reader deadlocked"
    finally:
        release.set()
    results = threads.join()
    assert results["reader"] == (8101, None, False)
    assert os.environ["WEBHOOK_PORT"] == "8101"


def test_concurrent_writer_rollbacks_and_commits_never_leak_sentinel_to_discovery_readers(home, threads, monkeypatch):
    """Under sustained concurrent commits and rollbacks, discovery-locked readers never deadlock,
    never raise, and never observe an uncommitted-only sentinel value."""
    from gateway import bridged_env
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    _manager().discover_and_load()
    ready = [threading.Event(), threading.Event()]
    stop = threading.Event()

    def writer():
        for ev in ready:
            assert ev.wait(_JOIN_SECONDS), "reader never started"
        for i in range(30):
            if i % 3 == 0:
                committed_port = "8102" if (i // 3) % 2 == 0 else "8101"
                with yaml_env_transaction():
                    yaml_env_setter()("WEBHOOK_PORT", committed_port)
                    time.sleep(0)
            else:
                with contextlib.suppress(RuntimeError), yaml_env_transaction():
                    yaml_env_setter()("WEBHOOK_PORT", "9999")
                    time.sleep(0)
                    raise RuntimeError("rollback")
        stop.set()

    def make_reader(idx):
        def reader():
            observed = []
            ready[idx].set()
            while not stop.is_set() or not observed:
                with _manager()._discovery_lock:
                    cfg = load_gateway_config(strict=True)
                observed.append(cfg.platforms[Platform.WEBHOOK].extra.get("port"))
                time.sleep(0)
            return observed, bridged_env.current_committed_env()
        return reader

    threads.start("reader-1", make_reader(0))
    threads.start("reader-2", make_reader(1))
    threads.start("writer", writer)
    results = threads.join()
    for name in ("reader-1", "reader-2"):
        observed, leaked_view = results[name]
        assert observed, f"{name} completed zero reads"
        assert 9999 not in observed, f"{name} observed uncommitted sentinel 9999"
        assert set(observed) <= {8101, 8102}, f"{name} observed unexpected ports: {set(observed)}"
        assert leaked_view is None
    assert os.environ.get("WEBHOOK_PORT") != "9999"


def test_yaml_env_ref_expansion_uses_committed_read_view_on_rollback(home, threads, monkeypatch):
    """During a discovery-locked config load, ${VAR} / ${env:VAR} expansion in config.yaml must read
    the committed read view rather than uncommitted bridged writes that later roll back."""
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    with (home / "config.yaml").open("a", encoding="utf-8") as f:
        f.write(
            "    extra:\n"
            "      ref_bare: '${WEBHOOK_SECRET}'\n"
            "      ref_explicit: '${env:WEBHOOK_SECRET}'\n"
        )
    yaml_env_setter()("WEBHOOK_SECRET", "committed-val")
    _manager().discover_and_load()
    written, release = threading.Event(), threading.Event()

    def writer():
        with contextlib.suppress(RuntimeError), yaml_env_transaction():
            yaml_env_setter()("WEBHOOK_SECRET", "uncommitted-val")
            written.set()
            assert release.wait(_JOIN_SECONDS)
            raise RuntimeError("rollback")

    def reader():
        with _manager()._discovery_lock:
            cfg = load_gateway_config(strict=True)
            extra = cfg.platforms[Platform.WEBHOOK].extra
            return extra.get("ref_bare"), extra.get("ref_explicit")

    threads.start("writer", writer)
    assert written.wait(_JOIN_SECONDS)
    try:
        threads.start("reader", reader)
        threads.threads[-1].join(_JOIN_SECONDS)
        assert not threads.threads[-1].is_alive(), "reader deadlocked"
    finally:
        release.set()
    results = threads.join()
    assert results["reader"] == ("committed-val", "committed-val")
    assert os.environ["WEBHOOK_SECRET"] == "committed-val"


def test_mixed_case_bridged_writes_canonicalize_prior_and_restore_committed_value(home, threads, monkeypatch):
    """Writing mixed-case spellings of the same env var in one transaction must deduplicate load.prior
    by canonical env key so committed_process_env(), discovery-locked loads, and rollback all preserve
    the pre-transaction committed value (critical on case-insensitive Windows os.environ)."""
    from gateway.bridged_env import committed_process_env
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    _manager().discover_and_load()
    written, release = threading.Event(), threading.Event()

    def writer():
        with contextlib.suppress(RuntimeError), yaml_env_transaction():
            yaml_env_setter()("webhook_port", "8102")
            yaml_env_setter()("WEBHOOK_PORT", "8103")
            written.set()
            assert release.wait(_JOIN_SECONDS)
            raise RuntimeError("rollback")

    def reader():
        with _manager()._discovery_lock:
            snap_port = committed_process_env().get("WEBHOOK_PORT")
            cfg = load_gateway_config(strict=True)
            return snap_port, cfg.platforms[Platform.WEBHOOK].extra.get("port")

    threads.start("writer", writer)
    assert written.wait(_JOIN_SECONDS)
    try:
        threads.start("reader", reader)
        threads.threads[-1].join(_JOIN_SECONDS)
        assert not threads.threads[-1].is_alive(), "reader deadlocked"
    finally:
        release.set()
    results = threads.join()
    assert results["reader"] == ("8101", 8101)
    assert os.environ["WEBHOOK_PORT"] == "8101"


def test_drop_bridged_env_preserves_operator_allow_all_set_during_unrelated_transaction(home, threads, monkeypatch):
    """If GATEWAY_ALLOW_ALL_USERS is unset before a transaction and an operator sets it while the writer
    holds YAML_ENV_LOCK editing an unrelated key, drop_bridged_env(committed_process_env()) must preserve it."""
    from gateway.bridged_env import committed_process_env
    from gateway.config_loader import drop_bridged_env
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction

    _setup_webhook_home(home, monkeypatch, port="8101")
    assert "GATEWAY_ALLOW_ALL_USERS" not in os.environ
    written, release = threading.Event(), threading.Event()

    def writer():
        with yaml_env_transaction():
            yaml_env_setter()("WEBHOOK_PORT", "8102")
            written.set()
            assert release.wait(_JOIN_SECONDS)

    def reader():
        env = committed_process_env()
        return drop_bridged_env(env).get("GATEWAY_ALLOW_ALL_USERS")

    threads.start("writer", writer)
    assert written.wait(_JOIN_SECONDS)
    try:
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
        threads.start("reader", reader)
        threads.threads[-1].join(_JOIN_SECONDS)
        assert not threads.threads[-1].is_alive(), "reader deadlocked"
    finally:
        release.set()
    results = threads.join()
    assert results["reader"] == "true"


def test_bridged_allow_all_users_stays_coherent_with_committed_read_view_across_commit(home, threads, monkeypatch):
    """If a writer commits a bridged allow_all_users change while a reader is inside committed_env_read_view(),
    bridged_allow_all_users() must stay coherent with committed_env_get('GATEWAY_ALLOW_ALL_USERS') inside
    the view and reflect the newly committed grant after exiting."""
    from gateway import config_loader
    from gateway.bridged_env import committed_env_get, committed_env_read_view
    from gateway.platforms._shared import yaml_env_transaction

    assert "GATEWAY_ALLOW_ALL_USERS" not in os.environ
    in_tx, view_entered, committed = threading.Event(), threading.Event(), threading.Event()

    def writer():
        with yaml_env_transaction():
            config_loader.bridge_core_env_settings({"allow_all_users": True}, {})
            in_tx.set()
            assert view_entered.wait(_JOIN_SECONDS)
        committed.set()

    def reader():
        with committed_env_read_view():
            before_env = committed_env_get("GATEWAY_ALLOW_ALL_USERS")
            before_grant = config_loader.bridged_allow_all_users()
            view_entered.set()
            assert committed.wait(_JOIN_SECONDS)
            after_commit_in_view_env = committed_env_get("GATEWAY_ALLOW_ALL_USERS")
            after_commit_in_view_grant = config_loader.bridged_allow_all_users()
        after_exit_env = committed_env_get("GATEWAY_ALLOW_ALL_USERS")
        after_exit_grant = config_loader.bridged_allow_all_users()
        return (
            before_env,
            before_grant,
            after_commit_in_view_env,
            after_commit_in_view_grant,
            after_exit_env,
            after_exit_grant,
        )

    threads.start("writer", writer)
    assert in_tx.wait(_JOIN_SECONDS)
    threads.start("reader", reader)
    results = threads.join()
    assert results["reader"] == (None, None, None, None, "true", "true")


@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("rollback", [True, False])
def test_launch_scope_keeps_one_publication_through_discovery(home, threads, initial, rollback):
    """A host started after the concurrent writer exits still belongs to the discovery read view."""
    from gateway import config_loader
    from gateway.bridged_env import committed_env_read_view, read_bridge_state
    from gateway.platforms._shared import yaml_env_setter, yaml_env_transaction
    from hermes_cli.plugins_loader import DiscoveryLock
    from tui_gateway.launch_profile_policy import launch_secret_scope

    users, grant = "TELEGRAM_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"
    ready, release, finished = threading.Event(), threading.Event(), threading.Event()

    def publish(allow):
        config_loader.bridge_core_env_settings({"allow_all_users": allow}, {})
        yaml_env_setter()(users, "111" if allow else "222")

    def scope_pair():
        scope = launch_secret_scope(home, process_home=True)
        return scope.get(users), scope.get(grant)

    with yaml_env_transaction():
        publish(initial)
    before = scope_pair()
    assert before == (("111", "true") if initial else ("222", None))

    def writer():
        try:
            with yaml_env_transaction():
                publish(not initial)
                ready.set()
                assert release.wait(_JOIN_SECONDS)
                if rollback:
                    raise ValueError("cancel publication")
        except ValueError as error:
            assert rollback and str(error) == "cancel publication"
        finally:
            finished.set()

    threads.start("writer", writer)
    assert ready.wait(_JOIN_SECONDS)
    try:
        with DiscoveryLock(), yaml_env_transaction():
            release.set()
            assert finished.wait(_JOIN_SECONDS)
            assert scope_pair() == before
            with committed_env_read_view():
                env, captured = read_bridge_state()
                assert (env.get(users), captured.value) == before
                env.pop(users)
            assert scope_pair() == before
    finally:
        release.set()
    threads.join()
    after = ("222", None) if initial else ("111", "true")
    assert scope_pair() == (before if rollback else after)
