"""A platform's adapter is rebuilt when the plugin that owns the platform changes.

One plugin is removed and another registers the same platform name: ``reload-plugins`` swaps the
registration, but the build print hashed only "a plugin registers it", so the reconcile saw nothing to do
and the first plugin's adapter kept running until the gateway restarted. The print now carries the owner:
its plugin key, because two plugins (``east/chat`` and ``west/chat``) can share one manifest name.
"""
import os
from pathlib import Path

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.run_platform_reconcile import plan_platform_changes, platform_build_print
from tests.fixtures.child_env import hermes_child_env
from tests.gateway.test_multiplex_hot_serve_live import control, start_daemon, stop, tail
from tests.gateway.test_platform_hot_start import _reconcile
from tests.waiting import wait_until

_ADAPTER = '''import os
from pathlib import Path

from gateway.config import Platform
from gateway.platforms.base import BasePlatformAdapter, SendResult

OWNER = "{owner}"


def _note(what):
    with (Path(os.environ["HERMES_HOME"]) / "swapchat.log").open("a", encoding="utf-8") as log:
        log.write(f"{{what}} {{OWNER}} {{os.getpid()}}\\n")


class SwapChatAdapter(BasePlatformAdapter):
    def __init__(self, config):
        super().__init__(config=config, platform=Platform("swapchat"))

    async def connect(self, *, is_reconnect=False):
        self._mark_connected()
        _note("up")
        return True

    async def disconnect(self):
        self._mark_disconnected()
        _note("down")

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="1")

    async def get_chat_info(self, chat_id):
        return {{"name": chat_id, "type": "dm"}}


def register(ctx):
    ctx.register_platform(name="swapchat", label="Swap Chat", adapter_factory=SwapChatAdapter,
                          check_fn=lambda: True, validate_config=lambda _cfg: True,
                          is_connected=lambda _cfg: True)
'''


def _plugin(home, key, name=None):
    """A plugin at ``plugins/<key>`` (its plugin key) with manifest ``name`` (default: the key)."""
    plugin = home / "plugins" / key
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name or key}\nversion: '1.0'\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_ADAPTER.format(owner=key), encoding="utf-8")


def _plugins(home):
    for key in ("owner-a", "owner-b"):
        _plugin(home, key)
    for key in ("east/chat", "west/chat"):  # two plugins, one manifest name
        _plugin(home, key, name="chat")


def _enable(home, *keys):
    """Whole-file replace, as config writers do: a racing read sees before or after."""
    staged = home / ".config.yaml.new"
    staged.write_text("gateway:\n  multiplex_profiles: false\n"
                      f"plugins:\n  enabled: [{', '.join(keys)}]\n  disabled: []\n"
                      "platforms:\n  swapchat:\n    enabled: true\n", encoding="utf-8")
    os.replace(staged, home / "config.yaml")


@pytest.fixture
def plugin_home(tmp_path, monkeypatch):
    from hermes_cli import plugins

    home = tmp_path / "home"
    _plugins(home)
    _enable(home, "owner-a")
    (home / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins._reset_plugin_managers_for_tests()
    plugins.discover_plugins()
    yield home
    plugins._reset_plugin_managers_for_tests()


with_home = pytest.mark.parametrize("with_home", [False, True], ids=["config-only", "with-home"])


@with_home
@pytest.mark.parametrize("first, swap_to, restarts", [
    ("owner-a", "owner-b", True), ("east/chat", "west/chat", True), ("owner-a", "owner-a", False)],
    ids=["another plugin takes the platform over", "a plugin with the same manifest name takes it over",
         "the same plugin reloads"])
def test_only_a_change_of_owning_plugin_restarts_the_live_adapter(plugin_home, with_home, first, swap_to, restarts):
    from hermes_cli import plugins

    platform, config = Platform("swapchat"), PlatformConfig(enabled=True)
    read_home = plugin_home if with_home else None
    _enable(plugin_home, first)
    plugins.discover_plugins(force=True)
    built = platform_build_print(platform, config, read_home)
    assert platform_build_print(platform, config, read_home) == built  # nothing changed: the same print

    _enable(plugin_home, swap_to)
    plugins.discover_plugins(force=True)
    wanted = platform_build_print(platform, config, read_home)

    assert built.differs(wanted) is restarts
    plan = plan_platform_changes({platform: wanted}, {platform: built}, {platform})
    assert plan.restart == ((platform,) if restarts else ()) and not plan.start and not plan.stop


@with_home
def test_the_same_owner_keeps_its_print_across_reloads_and_a_disable(plugin_home, with_home):
    """A force reload that changes other plugins, then the owner disabled and enabled again."""
    from gateway.platform_registry import platform_registry
    from hermes_cli import plugins

    noise = plugin_home / "plugins" / "unrelated"
    noise.mkdir()
    (noise / "plugin.yaml").write_text("name: unrelated\nversion: '1.0'\n", encoding="utf-8")
    (noise / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    platform, config = Platform("swapchat"), PlatformConfig(enabled=True)
    read_home = plugin_home if with_home else None
    built = platform_build_print(platform, config, read_home)

    _enable(plugin_home, "owner-a", "unrelated")
    plugins.discover_plugins(force=True)
    assert platform_build_print(platform, config, read_home) == built

    _enable(plugin_home)
    plugins.discover_plugins(force=True)
    assert "swapchat" not in platform_registry.registered_names()
    _enable(plugin_home, "owner-a")
    plugins.discover_plugins(force=True)
    assert platform_build_print(platform, config, read_home) == built


def test_a_named_profile_keeps_the_print_of_a_platform_registered_outside_its_scope(tmp_path, monkeypatch):
    """The profile's plugin manager holds no registration for the platform (it is registered process-wide):
    the print at startup equals the one a later reconcile takes, across a reload of the profile's plugins."""
    from gateway.platform_registry import PlatformEntry, platform_registry
    from gateway.run import _profile_runtime_scope
    from hermes_cli import plugins

    root = tmp_path / "state"
    named = root / "profiles" / "blue"
    _plugins(named)
    _enable(named, "owner-a")
    monkeypatch.setenv("HERMES_HOME", str(root))
    plugins._reset_plugin_managers_for_tests()
    platform_registry.register(PlatformEntry(name="rootchat", label="Root Chat", adapter_factory=lambda cfg: None,
                                             check_fn=lambda: True, source="plugin", plugin_name="root-owner"))
    try:
        with _profile_runtime_scope(named, hydrate_secrets=False):
            plugins.discover_plugins()
            platform, config = Platform("rootchat"), PlatformConfig(enabled=True)
            manager = plugins.get_plugin_manager()
            assert manager.scope_key == platform_registry.current_scope_key() == str(named.resolve())
            assert not [r for r in manager._registration_order if r.kind == "platform" and r.key == "rootchat"]
            startup = platform_build_print(platform, config, named)
            _enable(named, "owner-b")
            plugins.discover_plugins(force=True)
            later = platform_build_print(platform, config, named)
    finally:
        platform_registry.unregister("rootchat")
        plugins._reset_plugin_managers_for_tests()
    assert later == startup
    assert not plan_platform_changes({platform: later}, {platform: startup}, {platform})


def test_a_deferred_platform_keeps_its_print_once_its_plugin_loads(tmp_path, monkeypatch):
    """A bundled platform registers as a not-yet-imported loader; the print names its plugin without
    importing it, and by the name its entry carries once imported."""
    from gateway.platform_registry import platform_registry
    from hermes_cli import plugins

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins._reset_plugin_managers_for_tests()
    try:
        plugins.discover_plugins()
        platform, config = Platform("ntfy"), PlatformConfig(enabled=True)
        deferred = platform_build_print(platform, config, None)
        assert "ntfy" in platform_registry.pending_names()  # taking the print imported nothing
        entry = platform_registry.get("ntfy")
        assert entry is not None and entry.plugin_name and "ntfy" not in platform_registry.pending_names()
        assert platform_build_print(platform, config, None) == deferred
    finally:
        plugins._reset_plugin_managers_for_tests()


def test_a_platform_no_plugin_owns_keeps_its_print(plugin_home):
    """A registration core makes itself, as it does for the relay (no owning plugin): stable across calls
    and across a reload that changes which plugins are loaded."""
    from gateway.platform_registry import PlatformEntry, platform_registry
    from hermes_cli import plugins

    platform_registry.register(PlatformEntry(name="corechat", label="Core Chat", adapter_factory=lambda cfg: None,
                                             check_fn=lambda: True, source="builtin"))
    try:
        platform, config = Platform("corechat"), PlatformConfig(enabled=True)
        built = platform_build_print(platform, config, plugin_home)
        _enable(plugin_home, "owner-b")
        plugins.discover_plugins(force=True)
        wanted = platform_build_print(platform, config, plugin_home)
    finally:
        platform_registry.unregister("corechat")
    assert wanted == built
    assert not plan_platform_changes({platform: wanted}, {platform: built}, {platform})


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike
@pytest.mark.parametrize("first, second", [("owner-a", "owner-b"), ("east/chat", "west/chat")],
                         ids=["another plugin", "a plugin with the same manifest name"])
def test_a_running_gateway_swaps_the_adapter_to_the_new_owning_plugin(tmp_path, first, second):
    """Live: a real ``hermes gateway run``; each plugin's adapter logs its connect and disconnect with
    the process id, so "the live adapter is the second plugin's" and "the same process" are both read
    from the log."""
    user, root = tmp_path / "user", tmp_path / "state"
    user.mkdir()
    root.mkdir(mode=0o700)
    _plugins(root)
    _enable(root, first)
    repo = Path(__file__).resolve().parents[2]
    env = hermes_child_env(("PATH", "LANG", "TZ"))
    env.update(HOME=str(user), HERMES_HOME=str(root), PYTHONPATH=str(repo), PYTHONUNBUFFERED="1")
    mux = {"root": root, "env": env, "log": tmp_path / "gateway.log"}
    log = root / "swapchat.log"

    def _events():
        return [line.split() for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    proc, _desc = start_daemon(mux)
    try:
        wait_until(lambda: [e[:2] for e in _events()] == [["up", first]], timeout=30, interval=0.1,
                   what="the first plugin's adapter to connect")
        answer = _reconcile(root)  # control: the same owner, nothing restarts
        assert answer["restarted"] == [] and answer["platforms"]["swapchat"] == "connected", (answer, tail(mux))

        _enable(root, second)
        assert control(root, "reload-plugins", timeout=60)["reloaded"] is True
        answer = _reconcile(root)
        assert answer["restarted"] == ["swapchat"] and answer["platforms"]["swapchat"] == "connected", (
            answer, tail(mux))
        events = _events()
        assert [e[:2] for e in events] == [["up", first], ["down", first], ["up", second]], events
        assert len({e[2] for e in events}) == 1 and proc.poll() is None, (events, tail(mux))
    finally:
        stop(proc, expect=None)
