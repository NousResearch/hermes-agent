"""Gateway start reloads its platform config after the left-core migration installs a platform plugin.

``start_gateway`` loads the gateway config before the migration runs (config verdicts come before the
duplicate-instance guard), so a home whose platform left core (Yuanbao, Home Assistant) got the plugin
installed by this very start but served it only on the next one.
"""

import asyncio
import threading
from types import SimpleNamespace

import pytest

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed", [False, True], ids=["before-runner-start", "after-runner-start"])
async def test_named_launch_connects_a_platform_when_migration_installs_it(tmp_path, monkeypatch, delayed):
    from gateway import run_runtime
    from gateway.platform_registry import PlatformEntry, platform_registry
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.runtime_ownership import process_ownership
    from hermes_constants import get_hermes_home

    root = tmp_path / "fixture" / ".hermes"
    home = root / "profiles" / "work"
    home.mkdir(parents=True)
    (root / "config.yaml").write_text("gateway: {multiplex_profiles: true}\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "agent: {environment_probe: false}\nplatforms: {homeassistant: {enabled: true}}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setattr("hermes_constants._default_hermes_root_memo", None)
    monkeypatch.setattr(Platform, "_value2member_map_", Platform._value2member_map_.copy())
    monkeypatch.setattr(Platform, "_member_map_", Platform._member_map_.copy())
    monkeypatch.setattr("gateway.run_catalog_recovery._start", None)
    monkeypatch.setattr("gateway.run_platform_reconcile._RECOVERY_HEAD_START_SECS", 0 if delayed else 30)
    monkeypatch.setattr("hermes_cli.plugin_catalog._download_live_catalog", lambda _httpx: b'{"entries":[]}')
    monkeypatch.setenv("HERMES_STARTUP_WARMUP_TIMEOUT", "0")

    loop = asyncio.get_running_loop()
    installing = asyncio.Event()
    release_install = threading.Event()
    ready = asyncio.Event()
    initial_watch_done = asyncio.Event()
    finished = asyncio.Event()
    reconciled = asyncio.Event()
    initial_platforms = []
    receipts = []
    connections = []

    class Adapter(BasePlatformAdapter):
        async def connect(self, *, is_reconnect=False):
            connections.append(self.platform.value)
            self._mark_connected()
            return True

        async def disconnect(self):
            self._mark_disconnected()

        async def send(self, *args, **kwargs):
            raise AssertionError("this fixture has no chat")

        async def get_chat_info(self, chat_id):
            raise AssertionError("this fixture has no chat")

    def install(_url, *, catalog_name, **kwargs):
        assert catalog_name == "homeassistant"
        assert get_hermes_home() == home
        loop.call_soon_threadsafe(installing.set)
        assert release_install.wait(timeout=30)
        (home / "plugins" / catalog_name).mkdir(parents=True)
        platform_registry.register(PlatformEntry(
            name=catalog_name, label="Home Assistant", source="plugin", plugin_name=catalog_name,
            adapter_factory=lambda config: Adapter(config, Platform(catalog_name)),
            check_fn=lambda: True, is_connected=lambda config: config.enabled,
        ))
        return {"ok": True}

    class Runner(gateway_run.GatewayRunner):
        def __init__(self, config):
            assert not config.multiplex_profiles
            initial_platforms.append({platform.value for platform in config.platforms})
            super().__init__(config)

        async def _profile_reconcile_watcher(self):
            await super()._profile_reconcile_watcher(interval=float("inf"))

        async def _watch_platforms_during_warmup(self):
            await super()._watch_platforms_during_warmup()
            initial_watch_done.set()

        async def reconcile_profile_platforms(self, profile_name, *, reason):
            receipt = await super().reconcile_profile_platforms(profile_name, reason=reason)
            if reason == "plugin-installed":
                receipts.append(receipt)
                reconciled.set()
            return receipt

    async def serve(_runner):
        ready.set()
        await finished.wait()

    async def no_listener(*args, **kwargs):
        return True

    async def start_api(runner, **kwargs):
        runner.session_api = SimpleNamespace(task=loop.create_future())

    async def stop_api(handle):
        handle.task.cancel()

    monkeypatch.setattr(gateway_run, "GatewayRunner", Runner)
    monkeypatch.setattr(run_runtime, "wait_gateway_runtime", serve)
    monkeypatch.setattr("gateway.control_socket.GatewayControlServer.start", no_listener)
    monkeypatch.setattr("gateway.run_runtime_listener.start_gateway_runtime_api", start_api)
    monkeypatch.setattr("gateway.run_api.stop_gateway_api", stop_api)
    monkeypatch.setattr("gateway.run_api.warm_gateway_dashboard", lambda runner: None)
    monkeypatch.setattr("hermes_cli.plugins_cmd.dashboard_install_plugin", install)

    task = asyncio.create_task(gateway_run.start_gateway(force=True, verbosity=None))
    try:
        await asyncio.wait_for(installing.wait(), 20)
        if delayed:
            await asyncio.wait_for(ready.wait(), 20)
            await asyncio.wait_for(initial_watch_done.wait(), 20)
            assert initial_platforms == [set()]
        else:
            assert initial_platforms == []
        assert connections == []
        assert receipts == []
        release_install.set()

        await asyncio.wait_for(ready.wait(), 20)
        if delayed:
            await asyncio.wait_for(reconciled.wait(), 20)
            assert receipts[0]["started"] == ["homeassistant"]
        else:
            assert initial_platforms == [{"homeassistant"}]
            assert receipts == []
        assert connections == ["homeassistant"]
    finally:
        release_install.set()
        finished.set()
        try:
            assert await asyncio.wait_for(task, 30)
        finally:
            platform_registry.unregister("homeassistant")
            process_ownership.close()


@pytest.mark.asyncio
async def test_a_platform_installed_by_this_start_is_in_the_runners_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin_installed = []
    seen = {}

    def load_config():
        platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True)}
        if plugin_installed:
            platforms[Platform.DISCORD] = PlatformConfig(enabled=True)  # stands in for the platform the plugin ships
        return GatewayConfig(platforms=platforms)

    def recover_at_startup(*, say=None, gateway_start=False):
        plugin_installed.append("homeassistant")
        return ["homeassistant"]

    class Runner:
        def __init__(self, config):
            seen["platforms"] = set(config.platforms)
            raise SystemExit(0)

    monkeypatch.setattr("gateway.run.load_gateway_config_for_runner", load_config)
    monkeypatch.setattr("gateway.config.load_gateway_config", load_config)
    monkeypatch.setattr("hermes_cli.left_core_migration.recover_at_startup", recover_at_startup)
    _no_catalog_scan(monkeypatch)
    monkeypatch.setattr("gateway.run._host_attach_or_none", lambda replace, force: _none())
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: None)
    monkeypatch.setattr("gateway.status.acquire_gateway_runtime_lock", lambda: True)
    monkeypatch.setattr("gateway.status.write_pid_file", lambda: None)
    monkeypatch.setattr("gateway.status.remove_pid_file", lambda: None)
    monkeypatch.setattr("gateway.status.release_gateway_runtime_lock", lambda: None)
    monkeypatch.setattr("hermes_logging.setup_logging", lambda hermes_home, mode: None)
    monkeypatch.setattr("gateway.run.GatewayRunner", Runner)

    with pytest.raises(SystemExit):
        await gateway_run.start_gateway(replace=False, verbosity=None)

    assert seen["platforms"] == {Platform.TELEGRAM, Platform.DISCORD}


@pytest.mark.asyncio
@pytest.mark.parametrize("installed", [["yuanbao"], []])
async def test_a_named_launch_stays_standalone_across_the_reload(tmp_path, monkeypatch, installed):
    """``hermes -p foo gateway run`` on a host with default + foo downgrades the implicit multiplex
    default to standalone and reserves only foo. The reload after the migration installed a platform
    must keep that verdict: a fresh decision re-enables multiplex and serves default's adapters,
    which this process never reserved. With or without an install, the runner gets foo's own platforms."""
    root = tmp_path / ".hermes"
    (root / "profiles" / "foo").mkdir(parents=True)
    (root / "config.yaml").write_text("model: {default: m}\nplatforms:\n  slack: {enabled: true, token: xoxb-default}\n", encoding="utf-8")
    (root / "profiles" / "foo" / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "foo"))
    monkeypatch.delenv("GATEWAY_MULTIPLEX_PROFILES", raising=False)
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    seen = {}
    decisions = []

    import hermes_cli.gateway_multiplex_mode as mux
    monkeypatch.setattr(mux, "log_multiplex_decision", decisions.append)

    class Runner(gateway_run.GatewayRunner):  # the multiplex preflight reads its class attributes
        def __init__(self, config):
            seen["multiplex"] = config.multiplex_profiles
            seen["served"] = [name for name, _home in gateway_run._multiplex_profile_homes(config)] \
                if config.multiplex_profiles else ["foo"]
            seen["default_slack"] = Platform.SLACK in config.platforms  # default's platform, not foo's
            raise SystemExit(0)

    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr("agent.secret_scope._AUTO_PINNED_HOME", None)

    def recover_at_startup(*, say=None, gateway_start=False):
        # The install reads this profile's env unscoped (manifest requires_env): it must not fail closed.
        seen["multiplex_active_at_migration"] = is_multiplex_active()
        return installed

    monkeypatch.setattr("hermes_cli.left_core_migration.recover_at_startup", recover_at_startup)
    _no_catalog_scan(monkeypatch)
    monkeypatch.setattr("gateway.run._host_attach_or_none", lambda replace, force: _none())
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **kw: None)
    monkeypatch.setattr("gateway.status.acquire_gateway_runtime_lock", lambda: True)
    monkeypatch.setattr("gateway.status.write_pid_file", lambda: None)
    monkeypatch.setattr("gateway.status.remove_pid_file", lambda: None)
    monkeypatch.setattr("gateway.status.release_gateway_runtime_lock", lambda: None)
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **kw: None)
    monkeypatch.setattr("hermes_logging.setup_logging", lambda hermes_home, mode: None)
    monkeypatch.setattr("gateway.run.GatewayRunner", Runner)

    try:
        with pytest.raises(SystemExit):
            await gateway_run.start_gateway(replace=False, verbosity=None)
    finally:
        set_multiplex_active(False)

    assert seen == {"multiplex": False, "served": ["foo"], "multiplex_active_at_migration": False,
                    "default_slack": False}
    assert [(d.enabled, d.source) for d in decisions] == [(True, "default"), (False, "guard")]  # no re-decision


@pytest.mark.asyncio
async def test_a_default_launch_keeps_its_reserved_homes_across_the_reload(tmp_path, monkeypatch):
    """The multiplexing half of the reload: the boot reserved default + foo, and the reloaded config
    keeps that reservation instead of rescanning profiles the process never reserved."""
    root = tmp_path / ".hermes"
    (root / "profiles" / "foo").mkdir(parents=True)
    (root / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    (root / "profiles" / "foo" / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("GATEWAY_MULTIPLEX_PROFILES", raising=False)
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    seen = {}

    class Runner(gateway_run.GatewayRunner):
        def __init__(self, config):
            seen["multiplex"] = config.multiplex_profiles
            seen["reserved"] = [name for name, _home in getattr(config, "_runtime_profile_homes", None) or ()]
            raise SystemExit(0)

    from agent.secret_scope import set_multiplex_active
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr("agent.secret_scope._AUTO_PINNED_HOME", None)
    monkeypatch.setattr("hermes_cli.left_core_migration.recover_at_startup",
                        lambda *, say=None, gateway_start=False: ["yuanbao"])
    _no_catalog_scan(monkeypatch)
    monkeypatch.setattr("gateway.run._host_attach_or_none", lambda replace, force: _none())
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **kw: None)
    monkeypatch.setattr("gateway.status.acquire_gateway_runtime_lock", lambda: True)
    monkeypatch.setattr("gateway.status.write_pid_file", lambda: None)
    monkeypatch.setattr("gateway.status.remove_pid_file", lambda: None)
    monkeypatch.setattr("gateway.status.release_gateway_runtime_lock", lambda: None)
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **kw: None)
    monkeypatch.setattr("hermes_logging.setup_logging", lambda hermes_home, mode: None)
    monkeypatch.setattr("gateway.run.GatewayRunner", Runner)

    try:
        with pytest.raises(SystemExit):
            await gateway_run.start_gateway(replace=False, verbosity=None)
    finally:
        set_multiplex_active(False)

    assert seen == {"multiplex": True, "reserved": ["default", "foo"]}


async def _none():
    return None


def _no_catalog_scan(monkeypatch):
    """The start's recovery also scans the plugin catalog for platforms the home has credentials for
    (seconds of parsing on a cold cache). These homes have none, and the recovery must finish inside the
    start's head start (``_RECOVERY_HEAD_START_SECS``) for the reload under test to run at all: under a
    loaded box an unstubbed scan outlived it, the start went on without the reload, and the test failed."""
    monkeypatch.setattr("hermes_cli.catalog_platforms.recover_in", lambda home, *, report: [])


def test_the_launch_homes_migration_reads_its_own_secrets_on_a_multiplexing_start(tmp_path, monkeypatch):
    """A default-profile gateway that multiplexes armed fail-closed secret reads while loading its
    config, before the migration runs. The launch home's install (its required-env check) must read
    the launch profile's own ``.env`` through its scope, not raise ``UnscopedSecretError``."""
    root = tmp_path / ".hermes"
    root.mkdir()
    (root / ".env").write_text("YUANBAO_APP_ID=launch-app\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("YUANBAO_APP_ID", raising=False)
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    from agent.secret_scope import get_secret, is_multiplex_active, set_multiplex_active
    read = []

    def recover_at_startup(*, say=None, gateway_start=False):
        read.append((str(hermes_constants.get_hermes_home()), get_secret("YUANBAO_APP_ID")))
        return []

    monkeypatch.setattr("hermes_cli.left_core_migration.recover_at_startup", recover_at_startup)
    from gateway.run_startup import recover_left_core_at_gateway_start
    previous = is_multiplex_active()
    set_multiplex_active(True)
    try:
        recover_left_core_at_gateway_start(multiplex_profiles=True)
    finally:
        set_multiplex_active(previous)

    assert read == [(str(root), "launch-app")]  # once: the launch home is the root
