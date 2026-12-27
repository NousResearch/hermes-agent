"""An updated platform plugin's adapter is rebuilt from the new code on ``reload-plugins``, live.

A plugin that registers a platform (the mobile connector's ``push``) used to keep its running adapter
across an update: the adapter's build print named the owning plugin by key only, which an in-place
update never changes, and a reload of already-loaded plugins re-wired handlers without reconciling
platforms. The gateway had to be restarted for the new adapter code to run.

The print now carries the owner's code revision (a digest of its source), so:

* an update of the platform plugin changes the print and the reload restarts just that adapter;
* a reload with no change, or an update of another plugin, leaves the print and the adapter alone.
"""
import asyncio
import shutil
import textwrap
from pathlib import Path

import pytest

from gateway.config import Platform
from gateway.run_platform_reconcile import plan_platform_changes, platform_build_print
from gateway.run_plugin_rewire import reload_plugins_verb

_NAME = "pushchat"

_PLATFORM_PLUGIN = '''
    from gateway.config import Platform
    from gateway.platforms.base import BasePlatformAdapter, SendResult

    CODE = "{code}"


    class Adapter(BasePlatformAdapter):
        code = CODE

        async def connect(self, *, is_reconnect=False):
            self._mark_connected()
            return True

        async def disconnect(self):
            self._mark_disconnected()

        async def send(self, chat_id, content, reply_to=None, metadata=None):
            return SendResult(success=True, message_id="1")

        async def get_chat_info(self, chat_id):
            return {{"name": chat_id, "type": "dm"}}


    def register(ctx):
        ctx.register_platform(
            name="pushchat", label="Push Chat", check_fn=lambda: True,
            adapter_factory=lambda cfg: Adapter(config=cfg, platform=Platform("pushchat")))
'''


def _write_platform_plugin(home: Path, code: str, version: str = "1.0") -> None:
    plugin = home / "plugins" / "pushchat-connector"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: pushchat-connector\nversion: '{version}'\ndescription: t\n",
                                        encoding="utf-8")
    (plugin / "__init__.py").write_text(textwrap.dedent(_PLATFORM_PLUGIN.format(code=code)), encoding="utf-8")
    # As an update's housekeeping does: bytecode is matched by size and whole-second mtime.
    shutil.rmtree(plugin / "__pycache__", ignore_errors=True)


def _write_bystander_plugin(home: Path, greeting: str) -> None:
    plugin = home / "plugins" / "bystander"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text("name: bystander\nversion: '1.0'\ndescription: t\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        f"def register(ctx):\n    ctx.register_command('hello', lambda raw: {greeting!r}, description='hello')\n",
        encoding="utf-8")


@pytest.fixture
def home(tmp_path, monkeypatch):
    from gateway.platform_registry import platform_registry
    from hermes_cli import plugins

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "gateway:\n  multiplex_profiles: false\n"
        "plugins:\n  enabled: [pushchat-connector, bystander]\n"
        f"platforms:\n  {_NAME}:\n    enabled: true\n", encoding="utf-8")
    (home / ".env").write_text("", encoding="utf-8")
    _write_platform_plugin(home, "v1")
    _write_bystander_plugin(home, "hi")
    plugins._reset_plugin_managers_for_tests()
    plugins.discover_plugins(force=True)
    try:
        yield home
    finally:
        plugins._reset_plugin_managers_for_tests()
        platform_registry.unregister(_NAME)


def _print(home: Path):
    from gateway.config import load_gateway_config
    platform = Platform(_NAME)
    return platform_build_print(platform, load_gateway_config().platforms[platform], home)


async def _boot(home: Path, config=None):
    """Boot's real prepare/connect path for the launch profile, with the plugin re-wire subscription."""
    from gateway.config import load_gateway_config
    from gateway.run import GatewayRunner
    from gateway.run_platform_reconcile import _credential_print
    from hermes_cli.plugins import get_plugin_manager

    runner = GatewayRunner(config or load_gateway_config())
    aborted, _count, _skipped, pending = await runner._start_prefilter_platforms()
    assert not aborted
    raw = await runner._start_connect_pending(pending)
    await runner._start_aggregate_connect_results(raw or [], [], [])
    await runner._note_boot_platform_signature()
    runner._primary_credential_print = _credential_print(home)  # no credential change: no plugin recovery
    runner._running = True
    runner._subscribe_plugin_rewire(get_plugin_manager())
    return runner


async def _reload(runner) -> dict:
    """The ``reload-plugins`` control verb, on its executor thread as the control socket runs it."""
    answer = await asyncio.to_thread(reload_plugins_verb(runner, asyncio.get_running_loop()))
    await asyncio.sleep(0)  # let the reloaded-event's own reconcile (a no-op by now) finish
    return answer


def test_an_updated_platform_plugin_gets_its_adapter_rebuilt_from_the_new_code(home, monkeypatch):
    from gateway import run_plugin_rewire
    monkeypatch.setattr(run_plugin_rewire, "_reconcile_plugin_mcp_servers", lambda *_a: None)
    platform = Platform(_NAME)

    async def scenario():
        runner = await _boot(home)
        first = runner.adapters[platform]
        assert first.code == "v1"

        # The update lands in place: same plugin key, new code and version.
        _write_platform_plugin(home, "v2", version="1.1")
        answer = await _reload(runner)
        assert answer["reloaded"] is True and answer["platforms_restarted"] == [_NAME], answer
        assert answer["platforms_pending"] is False and answer["adapters_rewired"] == 1, answer
        second = runner.adapters[platform]
        assert second is not first and second.code == "v2"
        assert first.is_connected is False and second.is_connected is True

        # Reloading again with nothing changed keeps the rebuilt adapter.
        answer = await _reload(runner)
        assert answer["platforms_restarted"] == [] and runner.adapters[platform] is second, answer
        return runner

    runner = asyncio.run(scenario())
    assert runner._primary_build_prints[platform] == _print(home).built()


def test_explicit_config_rebuilds_only_the_updated_plugin_without_reading_home_settings(home, monkeypatch):
    import os
    from gateway import run_plugin_rewire
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins

    monkeypatch.setattr(run_plugin_rewire, "_reconcile_plugin_mcp_servers", lambda *_a: None)
    monkeypatch.setenv("PUSHCHAT_SETTING", "launch")
    (home / "plugins/bystander/__init__.py").write_text(
        textwrap.dedent(_PLATFORM_PLUGIN.format(code="stable")).replace("pushchat", "otherchat"), encoding="utf-8")
    discover_plugins(force=True)
    platform, other = Platform(_NAME), Platform("otherchat")
    settings = PlatformConfig(enabled=True, extra={"source": "explicit"})
    config = GatewayConfig(multiplex_profiles=False, platforms={platform: settings, other: PlatformConfig(enabled=True)})

    async def scenario():
        runner = await _boot(home, config)
        old, steady = runner.adapters[platform], runner.adapters[other]
        (home / "config.yaml").write_text("plugins:\n  enabled: [pushchat-connector, bystander]\nplatforms: {}\n",
                                          encoding="utf-8")
        (home / ".env").write_text("PUSHCHAT_SETTING=edited\n", encoding="utf-8")
        _write_platform_plugin(home, "v2")
        answer = await _reload(runner)
        assert answer["platforms_restarted"] == [_NAME], answer
        assert not old.is_connected and runner.adapters[platform].code == "v2"
        assert runner.adapters[platform].config is settings and settings.extra["source"] == "explicit"
        assert runner.adapters[other] is steady and steady.is_connected
        assert os.environ["PUSHCHAT_SETTING"] == "launch"

    try:
        asyncio.run(scenario())
    finally:
        platform_registry.unregister("otherchat")


def test_updating_another_plugin_leaves_the_platform_adapter_running(home, monkeypatch):
    from gateway import run_plugin_rewire
    from hermes_cli.plugins import get_plugin_manager
    monkeypatch.setattr(run_plugin_rewire, "_reconcile_plugin_mcp_servers", lambda *_a: None)
    platform = Platform(_NAME)

    async def scenario():
        runner = await _boot(home)
        first = runner.adapters[platform]
        module = get_plugin_manager()._plugins["pushchat-connector"].module

        _write_bystander_plugin(home, "updated")
        answer = await _reload(runner)
        assert answer["reloaded"] is True and answer["platforms_restarted"] == [], answer
        # The sweep re-imported the platform plugin all the same; its adapter is not rebuilt for that.
        assert get_plugin_manager()._plugins["pushchat-connector"].module is not module
        assert runner.adapters[platform] is first and first.is_connected is True

    asyncio.run(scenario())


def test_the_build_print_follows_the_owning_plugins_code_not_its_reloads(home):
    from hermes_cli.plugins import discover_plugins

    boot = _print(home)
    discover_plugins(force=True)  # a reload of unchanged code
    assert not boot.differs(_print(home)) and _print(home) == boot

    _write_bystander_plugin(home, "updated")  # another plugin's update
    discover_plugins(force=True)
    assert _print(home) == boot

    _write_platform_plugin(home, "v2")  # this platform's plugin, updated in place (same version)
    assert _print(home) == boot  # on disk only: the running code is still the load that booted
    discover_plugins(force=True)
    updated = _print(home)
    assert boot.differs(updated)
    platform = Platform(_NAME)
    plan = plan_platform_changes({platform: updated}, {platform: boot.built()}, {platform})
    assert plan.restart == (platform,) and not plan.start and not plan.stop
