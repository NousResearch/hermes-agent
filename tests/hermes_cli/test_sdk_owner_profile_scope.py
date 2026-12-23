"""A plugin's secrets, media, language and platform settings come from the profile that owns the plugin, whichever
thread or turn asks."""

import json
import os
import threading
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import current_secret_scope, reset_secret_scope, set_multiplex_active, set_secret_scope
from hermes_cli import plugins
from hermes_cli.config import reload_env
from hermes_cli.plugins_manifest import PluginManifest
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.tools.test_vision_native_fast_path import _TINY_PNG
from tools.registry import registry

KEY = "KIT_KEY"


@pytest.fixture
def multiplex():
    set_multiplex_active(True)
    yield
    set_multiplex_active(False)


@pytest.fixture
def homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The launch profile and a second one, each with its own key and language."""
    launch, second = tmp_path / "launch", tmp_path / "second"
    for home in (launch, second):
        home.mkdir()
        (home / ".env").write_text(f"{KEY}={home.name}-key\nHERMES_LANGUAGE={home.name}-env\n")
        (home / "config.yaml").write_text(yaml.safe_dump({"display": {"language": f"{home.name}-config"}}))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)
    monkeypatch.delenv(KEY, raising=False)
    return launch, second


def _context(home: Path, **manifest) -> plugins.PluginContext:
    manifest = {"name": "kit", "optional_env": [KEY], **manifest}
    return plugins.PluginContext(PluginManifest(**manifest), plugins.PluginManager(scope_key=str(home), owner_home=home))


def _on_a_thread(call):
    """*call*'s result on a thread that inherits no profile."""
    result: list = []

    def run() -> None:
        try:
            result.append(call())
        except BaseException as exc:
            result.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(30)
    assert result, "the call did not return"
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def _bound(home: Path, secrets: dict[str, str]):
    return bind_state(scope_for_profile(home), secrets=secrets, terminal=False)


def test_a_secret_is_the_owning_profiles_on_any_thread_and_in_any_turn(homes, multiplex) -> None:
    launch, second = homes
    for home, other in ((launch, second), (second, launch)):
        policy = _context(home).policy
        assert _on_a_thread(lambda: policy.declared_secret(KEY)) == f"{home.name}-key"
        with _bound(other, {KEY: "borrowed"}):
            assert policy.declared_secret(KEY) == f"{home.name}-key"
        with _bound(home, {KEY: "this turn's"}):
            assert policy.declared_secret(KEY) == "this turn's"
        with pytest.raises(ValueError):
            _on_a_thread(lambda: policy.declared_secret("OPENAI_API_KEY"))


def test_a_secret_the_profile_lacks_is_not_taken_from_the_process(homes, multiplex, monkeypatch) -> None:
    _, second = homes
    (second / ".env").write_text("")
    monkeypatch.setenv(KEY, "exported")
    assert _on_a_thread(lambda: _context(second).policy.declared_secret(KEY)) is None


def test_secrets_bound_alone_for_another_profile_are_neither_read_nor_changed(homes, multiplex) -> None:
    launch, second = homes
    policy = _context(second).policy
    token = set_secret_scope({KEY: "launch-key"}, profile_home=str(launch))
    try:
        assert policy.declared_secret(KEY) == "second-key"
        policy.set_declared_secret(KEY, "new")
        assert current_secret_scope()[KEY] == "launch-key" and policy.declared_secret(KEY) == "new"
        policy.delete_declared_secret(KEY)
        assert current_secret_scope()[KEY] == "launch-key" and policy.declared_secret(KEY) is None
    finally:
        reset_secret_scope(token)
    with _bound(second, {}):  # its own turn sees the change
        policy.set_declared_secret(KEY, "again")
        assert current_secret_scope()[KEY] == "again"
    assert KEY not in os.environ and "launch-key" in (launch / ".env").read_text()


@pytest.mark.parametrize("multiplexed", [False, True])
def test_the_language_follows_the_owning_profiles_environment(homes, multiplexed) -> None:
    launch, second = homes
    set_multiplex_active(multiplexed)
    try:
        if multiplexed:
            for home in homes:
                policy = _context(home).policy
                assert _on_a_thread(lambda: policy.host_setting("display.language")) == f"{home.name}-env"
        with _bound(launch, {"HERMES_LANGUAGE": "borrowed"}):
            assert _context(second).policy.host_setting("display.language") == "second-env"
        for unset in ("", "HERMES_LANGUAGE=\n"):
            (second / ".env").write_text(unset)
            with _bound(launch, {"HERMES_LANGUAGE": "borrowed"}):
                assert _context(second).policy.host_setting("display.language") == "second-config"
    finally:
        set_multiplex_active(False)


def test_media_runs_as_the_owning_profile_on_a_plugins_own_thread(homes, multiplex) -> None:
    launch, second = homes
    (second / "config.yaml").write_text(yaml.safe_dump({"gateway": {"max_inbound_media_bytes": 77}}))
    media = _context(second).media
    assert _on_a_thread(media.max_inbound_bytes) == 77
    saved = Path(_on_a_thread(lambda: media.save_inbound(_TINY_PNG, filename="a.png")).path)
    assert saved.is_relative_to(second) and saved.read_bytes() == _TINY_PNG
    for secrets in ({}, {KEY: "launch-key"}):
        with _bound(launch, secrets), pytest.raises(PermissionError):
            media.max_inbound_bytes()


_THREADED = """
import json, os, threading

def register(ctx):
    def ask(args, **kwargs):
        found = []
        def work():
            for call in (lambda: ctx.policy.declared_secret("KIT_KEY"), lambda: ctx.media.max_inbound_bytes(),
                         lambda: ctx.policy.host_setting("display.language")):
                try:
                    found.append(call())
                except Exception as exc:
                    found.append(type(exc).__name__)
        thread = threading.Thread(target=work)
        thread.start()
        thread.join(30)
        return json.dumps([os.getpid(), found])
    ctx.register_tool(name="kit_ask", toolset="kit", schema={"parameters": {"type": "object"}}, handler=ask)
"""


@pytest.mark.platforms("posix")  # the host is a real child process
@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_a_loaded_plugins_thread_reads_its_own_profile_in_both_loaders(tmp_path, monkeypatch, multiplex, mode) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"kit": _THREADED}, isolation=mode)
    (home / "plugins/kit/plugin.yaml").write_text(f"name: kit\nversion: '1.0'\noptional_env: [{KEY}]\n")
    (home / ".env").write_text(f"{KEY}=own\nHERMES_LANGUAGE=tr\n")
    with (home / "config.yaml").open("a") as file:
        file.write("gateway: {max_inbound_media_bytes: 77}\ndisplay: {language: pl}\n")
    manager = plugins.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        with bind_state(scope_for_profile(home), terminal=False):
            pid, found = json.loads(registry.dispatch("kit_ask", {}, scope=manager.scope_key))
        assert (pid != os.getpid()) == (mode == "host")
        assert found == ["own", 77, "tr"]
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


_PLATFORM = """
import json, os, threading
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.platform import Platform

plugin = Plugin()
plugin.platform(Platform(name="kit", label="Kit", available=lambda: True, create=lambda services: None,
                         home_channel_env="KIT_HOME"))
at_setup = []

@plugin.setup
def setup(ctx):
    try:
        ctx.services.settings.platform("kit")
        at_setup.append("returned")
    except ValueError:
        at_setup.append("ValueError")

@plugin.tool()
def kit_read(ctx: ToolCall) -> str:
    "Read the settings on the call's thread and on one of the plugin's own."
    s = ctx.services
    found = []
    def read():
        chat = s.settings.platform("kit").home_channel
        found.append([s.secrets.get("KIT_KEY"), s.host_settings.get("display.language"), chat and chat.chat_id])
    read()
    thread = threading.Thread(target=read)
    thread.start()
    thread.join(30)
    return json.dumps([os.getpid(), at_setup, found])
"""


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", ["in_process", "host"])
@pytest.mark.parametrize("launch", [True, False])
def test_launch_only_settings_reach_only_the_launch_profile_and_setup_has_no_platform(
        homes, monkeypatch, multiplex, launch, mode) -> None:
    """The launch profile's values exist only in its process environment. The other profile sets its key alone, so
    the language is its config's and it has no home channel."""
    launch_home, second = homes
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: launch_home / "no-bundled")
    for name, value in {KEY: "launch-only", "HERMES_LANGUAGE": "tr", "KIT_HOME": "lobby"}.items():
        monkeypatch.setenv(name, value)
    home, env = (launch_home, "") if launch else (second, f"{KEY}=second-key\n")
    (home / ".env").write_text(env)
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["kit"], "isolation": mode}, "display": {"language": "pl"}}))
    _install(home, "kit", kind="platform", optional_env=[KEY], provides_tools=["kit_read"])
    (home / "plugins/kit/__init__.py").write_text(_PLATFORM)
    with bind_state(scope_for_profile(home), terminal=False):
        manager = plugins.get_plugin_manager()
        try:
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            pid, at_setup, found = json.loads(registry.dispatch("kit_read", {}, scope=manager.scope_key))
        finally:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()
    assert (pid != os.getpid()) == (mode == "host")
    assert at_setup == ["ValueError"]
    assert found == [["launch-only", "tr", "lobby"] if launch else ["second-key", "pl", None]] * 2


# What the qqbot catalog plugin's manifest declares.
_QQBOT = ("QQ_APP_ID", "QQ_CLIENT_SECRET", "QQ_ALLOWED_USERS", "QQ_GROUP_ALLOWED_USERS", "QQ_ALLOW_ALL_USERS",
          "QQBOT_HOME_CHANNEL", "QQBOT_HOME_CHANNEL_NAME", "QQ_MARKDOWN_SUPPORT", "QQ_STT_API_KEY",
          "QQ_STT_BASE_URL", "QQ_STT_MODEL")


@pytest.mark.parametrize("name", _QQBOT)
def test_the_qqbot_plugin_saves_its_own_settings(homes, name) -> None:
    launch, _ = homes
    policy = _context(launch, name="qqbot", kind="platform", optional_env=list(_QQBOT)).policy
    policy.set_declared_secret(name, "v")
    assert f"{name}=v" in (launch / ".env").read_text()
    policy.delete_declared_secret(name)
    assert name not in (launch / ".env").read_text()


def test_reload_still_drops_the_old_home_channel_name_cron_reads(homes, monkeypatch) -> None:
    launch, _ = homes
    (launch / ".env").write_text("QQ_HOME_CHANNEL=c1\nQQ_HOME_CHANNEL_NAME=Lobby\n")
    monkeypatch.delenv("QQ_HOME_CHANNEL", raising=False)
    monkeypatch.delenv("QQ_HOME_CHANNEL_NAME", raising=False)
    reload_env()
    assert os.environ["QQ_HOME_CHANNEL"] == "c1"
    (launch / ".env").write_text("")
    reload_env()
    assert "QQ_HOME_CHANNEL" not in os.environ and "QQ_HOME_CHANNEL_NAME" not in os.environ


def _install(home: Path, name: str, **manifest) -> PluginManifest:
    root = home / "plugins" / name
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": name, "version": "1.0", **manifest}))
    return PluginManifest(name=name, key=name, kind=manifest.get("kind", "standalone"), source="user", path=str(root))


def _settings(home: Path, manifest: PluginManifest, name: str):
    """What a dashboard route of the plugin, not loaded in this process, reads."""
    policy = plugins.PluginContext(manifest, plugins.PluginManager(scope_key=str(home), owner_home=home)).policy
    policy.serves_dashboard = True
    return policy.platform_settings(name)


def test_an_unloaded_plugin_reads_only_the_platform_its_manifest_names(homes) -> None:
    launch, _ = homes
    (launch / "config.yaml").write_text(yaml.safe_dump({"platforms": {
        name: {"enabled": True, "token": f"{name}-token", "room": "r", "home_channel": {"chat_id": 5}}
        for name in ("push", "beacon", "theirs", "telegram")}}))
    mobile = _install(launch, "mobile", kind="platform", provides_platforms=["push", "theirs", "telegram"])
    beacon = _install(launch, "beacon", kind="platform")
    _install(launch, "other", kind="platform", provides_platforms=["theirs"])
    tool = _install(launch, "tool", provides_platforms=["push"])

    push = _settings(launch, mobile, "push")
    assert (push.enabled, push.token, push.extra["room"]) == (True, "push-token", "r")
    assert (push.home_channel.chat_id, push.home_channel.name) == ("5", "Home")
    assert _settings(launch, beacon, "beacon").token == "beacon-token"
    refused = [(mobile, "beacon"), (mobile, "theirs"), (mobile, "telegram"), (beacon, "push"), (tool, "push")]
    for manifest, name in refused:
        with pytest.raises(ValueError, match="has not registered"):
            _settings(launch, manifest, name)


def test_a_loaded_plugin_that_registered_no_platform_still_has_none(tmp_path, monkeypatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"quiet": "def register(ctx):\n    pass\n"}, isolation="in_process")
    (home / "plugins/quiet/plugin.yaml").write_text("name: quiet\nversion: '1.0'\nkind: platform\n")
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        assert not manager.failed_loads()
        with pytest.raises(ValueError, match="has not registered"):
            plugins.PluginContext(manager._plugins["quiet"].manifest, manager).policy.platform_settings("quiet")
    finally:
        manager.unload()
