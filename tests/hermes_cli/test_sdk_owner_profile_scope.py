"""A plugin's secrets, media, language and platform settings come from the profile that owns the plugin, whichever
thread or turn asks."""

import asyncio
import json
import os
import threading
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.secret_sources import registry as secret_sources
from agent.secret_sources.base import FetchResult, SecretSource
from agent.subagents.routes import delegated_profile_scope
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import (
    current_secret_scope, get_secret, reset_secret_scope, set_multiplex_active, set_secret_scope)
from gateway.config_env import saved_platform_config, saved_platform_settings
from gateway.platform_adapter import platform_settings
from hermes_cli import env_loader, plugins
from hermes_cli.config import reload_env
from hermes_cli.plugin_media import PluginMedia
from hermes_cli.plugins_manifest import PluginManifest
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.tools.test_vision_native_fast_path import _TINY_PNG
from terminal_backends.terminal_scope import terminal_env
from tools.registry import registry
from tui_gateway import launch_profile_policy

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


def _exported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Values only the launch profile has: they are in the process environment and in no file."""
    monkeypatch.setenv(KEY, "launch-only")
    monkeypatch.setenv("HERMES_LANGUAGE", "tr")


@pytest.mark.parametrize("own_key", ["second-key", None])
def test_another_profiles_thread_reads_its_own_values_when_the_process_does_not_multiplex(
        homes, monkeypatch, own_key) -> None:
    launch, second = homes
    _exported(monkeypatch)
    (launch / ".env").write_text("")
    (second / ".env").write_text(f"{KEY}={own_key}\n" if own_key else "")
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes",
                        lambda: 1 if get_secret(KEY) == own_key else 0)
    theirs, own = _context(second), _context(launch)
    assert _on_a_thread(lambda: theirs.policy.declared_secret(KEY)) == own_key
    assert _on_a_thread(lambda: theirs.policy.host_setting("display.language")) == "second-config"
    assert _on_a_thread(theirs.media.max_inbound_bytes) == 1
    assert _on_a_thread(lambda: own.policy.declared_secret(KEY)) == "launch-only"
    assert _on_a_thread(lambda: own.policy.host_setting("display.language")) == "tr"
    _on_a_thread(lambda: theirs.policy.set_declared_secret(KEY, "new"))
    assert _on_a_thread(lambda: theirs.policy.declared_secret(KEY)) == "new"
    _on_a_thread(lambda: theirs.policy.delete_declared_secret(KEY))
    assert _on_a_thread(lambda: theirs.policy.declared_secret(KEY)) is None
    assert os.environ[KEY] == "launch-only" and (launch / ".env").read_text() == ""


def test_a_thread_started_in_a_delegated_profiles_turn_reads_that_profile(homes, monkeypatch) -> None:
    """Only the delegated turn is multiplexed, and a plain thread does not inherit that."""
    _, second = homes
    _exported(monkeypatch)
    policy = _context(second).policy
    with delegated_profile_scope(second):
        assert _on_a_thread(lambda: policy.declared_secret(KEY)) == "second-key"
        assert _on_a_thread(lambda: policy.host_setting("display.language")) == "second-env"


@pytest.mark.parametrize("multiplexed", [False, True])
def test_media_on_a_plugins_own_thread_keeps_to_the_owners_sandbox(homes, monkeypatch, tmp_path, multiplexed) -> None:
    launch, second = homes
    monkeypatch.setattr(PluginMedia, "accepts_images", lambda self: True)
    outside = tmp_path / "outside.png"
    outside.write_bytes(_TINY_PNG)

    def read(home: Path) -> str:
        media = _context(home).media
        return _on_a_thread(lambda: asyncio.run(media.native_image(str(outside), "What is it?"))).data_url

    set_multiplex_active(multiplexed)
    try:
        monkeypatch.setenv("TERMINAL_ENV", "local")
        (second / "config.yaml").write_text(yaml.safe_dump({"terminal": {"backend": "docker"}}))
        assert read(launch).startswith("data:image/png")
        with pytest.raises(ValueError):
            read(second)
    finally:
        set_multiplex_active(False)


@pytest.mark.parametrize("multiplexed", [False, True])
def test_the_launch_profiles_thread_keeps_a_sandbox_set_only_in_the_environment(
        homes, monkeypatch, tmp_path, multiplexed) -> None:
    launch, second = homes
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)  # the launch environment, frozen on first use
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    seen = []
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes",
                        lambda: seen.append(terminal_env("TERMINAL_ENV", "local")) or 0)
    set_multiplex_active(multiplexed)
    try:
        for home in (launch, second):
            _on_a_thread(_context(home).media.max_inbound_bytes)
    finally:
        set_multiplex_active(False)
    assert seen == ["docker", "local"]


class _Vault(SecretSource):
    """A secret source whose plugin asks for its own token while Hermes waits for the fetch."""

    name = "kitvault"
    label = "Kit Vault"

    def __init__(self, policy) -> None:
        self.policy, self.token = policy, None

    def fetch(self, cfg: dict, home_path: Path) -> FetchResult:
        self.token = self.policy.declared_secret(KEY)
        return FetchResult(secrets={"FROM_VAULT": "v"})


def test_a_secret_source_can_read_its_token_during_the_fetch(homes, multiplex) -> None:
    _, second = homes
    (second / "config.yaml").write_text(yaml.safe_dump(
        {"secrets": {"kitvault": {"enabled": True, "timeout_seconds": 5, "env": {"FROM_VAULT": "ref"}}}}))
    vault = _Vault(_context(second).policy)
    secret_sources.register_source(vault)
    try:
        assert env_loader.hydrate_profile_secret_sources(second) == {"FROM_VAULT": "v"}
        assert vault.token == "second-key"
    finally:
        env_loader.reset_secret_source_cache(second)
        secret_sources._reset_registry_for_tests()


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
    """As it is now: a key or language changed or removed while the plugin runs reaches its threads too."""
    home = _home_with_plugins(tmp_path, monkeypatch, {"kit": _THREADED}, isolation=mode)
    (home / "plugins/kit/plugin.yaml").write_text(f"name: kit\nversion: '1.0'\noptional_env: [{KEY}]\n")
    (home / ".env").write_text(f"{KEY}=own\nHERMES_LANGUAGE=tr\n")
    with (home / "config.yaml").open("a") as file:
        file.write("terminal: {backend: docker}\ndisplay: {language: pl}\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes",
                        lambda: 77 if terminal_env("TERMINAL_ENV") == "docker" else 1)
    manager = plugins.get_plugin_manager()

    def ask() -> list:
        with bind_state(scope_for_profile(home), terminal=False):
            pid, found = json.loads(registry.dispatch("kit_ask", {}, scope=manager.scope_key))
        assert (pid != os.getpid()) == (mode == "host")
        return found

    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        answers = [ask()]
        for env in (f"{KEY}=rotated\nHERMES_LANGUAGE=fr\n", ""):
            (home / ".env").write_text(env)
            answers.append(ask())
        assert [(key, language) for key, _, language in answers] == [("own", "tr"), ("rotated", "fr"), (None, "pl")]
        assert [sandboxed for _, sandboxed, _ in answers] == [77] * 3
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


def test_saved_settings_match_the_gateways_reading_of_the_same_block(homes) -> None:
    launch, _ = homes
    chat = {"chat_id": 5, "thread_id": 7, "name": "Lobby"}
    for home_channel in (chat, {"chat_id": 5}, {"chat_id": ""}, "lobby", None):
        (launch / "config.yaml").write_text(yaml.safe_dump({"platforms": {
            "telegram": {"enabled": True, "token": "t", "room": "r", "home_channel": home_channel}}}))
        assert saved_platform_settings(launch, "telegram") == platform_settings(saved_platform_config(launch, "telegram"))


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
