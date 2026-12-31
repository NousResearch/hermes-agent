"""Host settings, a plugin's legacy config section, its secrets and its own provider blocks, in both loaders."""

import asyncio
import contextvars
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from agent.subagent_lifecycle import bind_subagent_parent
from agent import safe_worker_policy
from browser import session_cloud
from hermes_cli import plugins
from hermes_cli.agent_plugins import PLUGIN_SCHEMA_V1
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from hermes_cli.config import _known_top_level_keys, remove_env_value
from hermes_cli.config_env_routing import UNDECLARED_ENV_NAMES, is_env_owned_elsewhere
from hermes_cli.left_core_migration import LEFT_CORE
from hermes_cli.plugin_sdk.adapters import _public_url
from hermes_cli.plugin_sdk.facts import HostModels
from hermes_cli.plugin_sdk.policy import HOST_SETTINGS
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins_context import PluginContext
from hermes_cli.web_server_plugin_profiles import run_hosted_request
from hermes_cli.plugins_discovery import scan_directory
from hermes_cli.plugins_manifest import parse_manifest_file
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_sdk.testing import FakeSecrets
from plugins.config_backends import remote
from plugins.config_backends.remote import credentials as remote_credentials
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.plugins.config_backends.stub_plane import StubPlane, remote_env
from tests.waiting import wait_until
from tools.calls import handle_function_call
from tools.web_tools import _get_extract_backend, _get_search_backend

# One entry runs `[method path, args, kwargs]` steps, so the tool and the command try exactly the same calls.
_KIT = """
import contextvars, json, os, pathlib, threading
from hermes_sdk import CommandContext, Plugin, ToolCall
from hermes_sdk.providers import BrowserProvider, DelegationProvider, TranscriptionProvider, TTSProvider, WebSearchProvider
from tests.waiting import wait_until

class Voice(TTSProvider):
    name = "voice-kit"
    def synthesize(self, text, output_path, **kwargs):
        return output_path

class Shadow(Voice):
    name = "providers"

class Ears(TranscriptionProvider):
    name = "voice-kit"
    def transcribe(self, file_path, **kwargs):
        return {"success": True}

class Search(WebSearchProvider):
    name = "voice-kit"
    def is_available(self):
        return True

class Pages(BrowserProvider):
    name = "voice-kit"
    def is_available(self):
        return True
    def create_session(self, task_id):
        return {}
    def close_session(self, session_id):
        return True
    def emergency_cleanup(self, session_id):
        return None

class Routes(DelegationProvider):
    name = "routes"
    def route_task(self, task, config):
        return {}

class Broken(Routes):
    name = "broken"
    def is_available(self):
        return False

class Keyless(Search):
    name = "keyless"
    def is_available(self):
        return False
    def is_keyless_available(self):
        return True

class Reader(Search):
    name = "reader"
    def supports_extract(self):
        return True

class Neither(Search):
    name = "neither"
    def supports_search(self):
        return False

class Local(Pages):
    name = "local"

class Loud(Pages):
    name = "Loud"

def refuses(self):
    return False

def raises(self):
    raise RuntimeError("no key")

plugin = Plugin()
for provider in (Voice(), Shadow(), Ears(), Search(), Keyless(), Reader(), Neither(), Pages(), Local(), Loud(), Routes(), Broken()):
    plugin.provider(provider)
for base in (Voice, Ears, Search, Pages):
    for name, answer in (("offline", refuses), ("raising", raises)):
        plugin.provider(type(name, (base,), {"name": name, "is_available": answer})())

def run(services, steps, now=None):
    out = [os.getpid()]
    for path, args, kwargs in json.loads(steps):
        if kwargs.pop("now", False):
            kwargs["now"] = now
        if path == "backends.update_config":
            name, values, *race = args
            seen = []
            def change(block):
                if race and not seen:
                    services.backends.update_config(name, lambda b: b.update(race[0]), family=kwargs["family"])
                seen.append(1)
                block.update(values)
            args = [name, change]
        target = services
        for part in path.split("."):
            target = getattr(target, part)
        try:
            out.append(target(*args, **kwargs))
        except (PermissionError, ValueError) as error:
            out.append(type(error).__name__)
    return out

@plugin.tool
def kit_tool(ctx: ToolCall, steps: str, how: str = "direct"):
    if how == "direct":
        return run(ctx.services, steps)
    out = pathlib.Path(how)
    def work():
        if out.suffix == ".late":
            wait_until(out.with_suffix(".go").exists, timeout=30, what="the tool call to return")
        answers = json.dumps(run(ctx.services, steps))
        out.with_suffix(".tmp").write_text(answers)
        out.with_suffix(".tmp").replace(out)
    context = contextvars.copy_context()
    thread = threading.Thread(target=(lambda: context.run(work)) if out.suffix == ".late" else work)
    thread.start()
    if out.suffix != ".late":
        thread.join()
    return [os.getpid()]

@plugin.command("kit")
def kit(ctx: CommandContext, args: str) -> str:
    return json.dumps(run(ctx.services, args, ctx))
"""

_RIVAL = """
from hermes_sdk import Plugin
from hermes_sdk.providers import TTSProvider

class Rival(TTSProvider):
    name = "rival"
    def synthesize(self, text, output_path, **kwargs):
        return output_path

plugin = Plugin()
plugin.provider(Rival())
"""

_CONFIG = {
    "display": {"language": "pl"},
    "terminal": {"cwd": "/work", "home_mode": "profile", "voice_kit_image": "img", "voice_kit_api_key": "S3CRET",
                 "voice_kit_pro_image": "other", "docker_image": "d", "rival_image": "r",
                 "voice_kit_lab_image": "other", "voice_kit_cfg_image": "other"},
    "browser": {"cloud_provider": "acme", "command_timeout": 41,
                "voice-kit": {"user_id": "u1", "token": "S3CRET"}, "camofox": {"user_id": "u2"}},
    "web": {"backend": "exa", "extract_backend": "exa"},
    "gateway": {"trust_env": False},
    "auxiliary": {"vision": {"model": "m", "api_key": "S3CRET", "base_url": "https://u:S3CRET@v.example/v1?key=S3CRET"}},
    "voice-kit": {"policy": {"browser": "deny"}, "both": "legacy"},
    "tts": {"use_gateway": True, "rival": {"voice": "x"}, "voice-kit": {"model": "t1"},
            "providers": {"mine": {"command": "say"}}},
    "stt": {"voice-kit": {"model": "s1"}},
    "transcription": {"voice-kit": {"model": "wrong"}},
    "delegation": {"backend": "default", "base_url": "https://u:S3CRET@d.example/v1", "api_key": "S3CRET"},
}


def _settings(mode: str) -> dict:
    return {"enabled": ["voice-kit", "voice-kit-pro"], "isolation": mode,
            "entries": {"voice-kit": {"settings": {"both": "entry"}}, "voice-kit-cfg": {}}}


# Core reads these without declaring them; the writer denylist holds the others.
_CORE_READS = ("GH_TOKEN", "GITHUB_TOKEN", "DAYTONA_API_KEY", "AWS_BEARER_TOKEN_BEDROCK", "GATEWAY_RELAY_SECRET",
               "BROWSER_CDP_URL", "HERMES_MODEL", "HERMES_PROVIDER_ACME_API_KEY", "OPENAI_API_KEY_2")
_DENYLISTED = ("HERMES_GATEWAY_SESSION", "HERMES_REDACT_SECRETS", "HERMES_YOLO_MODE")


def _install(home: Path, key: str, **manifest) -> None:
    """A plugin on disk that nothing enables or loads."""
    folder = home / "plugins" / key
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text(yaml.safe_dump({"name": folder.name, "version": "1.0", **manifest}))
    (folder / "__init__.py").write_text("def register(ctx):\n    pass\n")


@pytest.fixture(params=["in_process", "host"])
def kit(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mode = request.param
    home = _home_with_plugins(tmp_path, monkeypatch, {"voice-kit": _KIT, "voice-kit-pro": _RIVAL}, isolation=mode)
    (home / "plugins/voice-kit/plugin.yaml").write_text(yaml.safe_dump({
        "name": "voice-kit", "version": "1.0", "legacy_config_key": "voice-kit", "requires_env": ["KIT_NEEDED"],
        "optional_env": ["KIT_KEY", {"name": "KIT_EXTRA"}, "HTTPS_PROXY", "OPENAI_API_KEY", *_CORE_READS,
                         *_DENYLISTED, "LAB_NEEDED", "LAB_EXTRA"]}))
    _install(home, "voice-kit-lab", requires_env=[{"name": "LAB_NEEDED"}], optional_env=["LAB_EXTRA", "KIT_NEEDED"])
    (home / "config.yaml").write_text(yaml.safe_dump({**_CONFIG, "plugins": _settings(mode)}))
    # The terminal names: importing the gateway put the defaults of the home the test process started with there.
    for name in ("KIT_NEEDED", "KIT_KEY", "KIT_EXTRA", "LAB_EXTRA", "BROWSER_CDP_URL", "TERMINAL_CWD",
                 "TERMINAL_HOME_MODE"):
        monkeypatch.delenv(name, raising=False)
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    handler = plugins.get_plugin_command_handler("kit")

    def call(*steps: tuple, tool: bool = False) -> list:
        plan = json.dumps([[path, args, kwargs] for path, args, kwargs in steps])
        if tool:
            pid, *answers = json.loads(handle_function_call("kit_tool", {"steps": plan}))
        else:
            pid, *answers = json.loads(invoke_plugin_command(
                handler, plan, session_id="s", session_key="sk", platform="cli", source="cli"))
        assert (pid == os.getpid()) == (mode == "in_process")
        return answers

    try:
        assert not manager.failed_loads()
        yield home, call
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


def _stored(home: Path) -> dict:
    return yaml.safe_load((home / "config.yaml").read_text())


def _edit_config(home: Path, change) -> None:
    config = _stored(home)
    change(config)
    (home / "config.yaml").write_text(yaml.safe_dump(config))


def test_host_settings_read_only_listed_and_own_non_secret_keys(kit) -> None:
    home, call = kit
    _edit_config(home, lambda config: config["browser"].update(cdp_url="wss://x/?apiKey=S3CRET"))

    def read(*keys: str) -> list:
        return call(*(("host_settings.get", [key], {}) for key in keys), tool=True)

    assert read("display.language", "terminal.cwd", "terminal.home_mode", "browser.cloud_provider",
                "browser.command_timeout", "web.backend", "gateway.trust_env", "gateway.max_inbound_media_bytes",
                "voice.silence_threshold", "voice.voice_chat_mode", "auxiliary.vision.model",
                "auxiliary.vision.base_url", "browser.snapshot_threshold") == [
        "pl", "/work", "profile", "acme", 41, "exa", False, 134217728, 200, "auto", "m", "https://v.example/v1", None]
    assert read("terminal.voice_kit_image", "terminal.voice_kit_unset", "browser.voice-kit.user_id") == ["img", None, "u1"]
    refused = ["terminal.voice_kit_lab_image", "terminal.voice_kit_cfg_image",  # installed but off, only configured
               "terminal.voice_kit_api_key", "terminal.voice_kit_pro_image", "terminal.voice_kit_", "terminal.rival_image",
               "terminal.docker_image", "terminal", "terminal.voice_kit_image.x", "browser", "browser.cdp_url",
               "browser.voice-kit", "browser.voice-kit.token", "browser.camofox.user_id", "web.provider_tier",
               "auxiliary.vision.api_key", "auxiliary.vision", "model.api_key", "gateway.api_port", "voice-kit.both", ""]
    assert read(*refused) == ["ValueError"] * len(refused)


def test_no_listed_host_setting_is_named_like_a_credential() -> None:
    from agent.redact import is_secret_field_name

    assert not [key for key in HOST_SETTINGS if any(map(is_secret_field_name, key.split(".")))]


def _context(home: Path, name: str, **manifest) -> PluginContext:
    return PluginContext(plugins.PluginManifest(name=name, **manifest),
                         plugins.PluginManager(scope_key=str(home), owner_home=home))


@pytest.mark.parametrize(("name", "key"), [
    ("docker", "terminal.docker_image"), ("ssh", "terminal.ssh_host"), ("container", "terminal.container_cpu"),
    ("camofox", "browser.cdp_url"), ("dialog", "terminal.dialog.x"),
])
def test_a_plugin_named_after_a_core_prefix_reads_no_core_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, key: str,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="cannot read the host setting"):
        _context(tmp_path, name).policy.host_setting(key)


@pytest.mark.parametrize(("requires", "order"), [
    ([], ["foo", "foo-bar"]), (["foo-bar"], ["foo-bar", "foo"]), ([], ["foo"]),
])
def test_a_siblings_settings_are_refused_whatever_loads_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires: list[str], order: list[str],
) -> None:
    reader = """
SEEN = []
def register(ctx):
    for key in ("terminal.foo_image", "terminal.foo_bar_image"):
        try:
            SEEN.append(ctx.policy.host_setting(key))
        except ValueError:
            SEEN.append("refused")
    ctx.state.set("seen", SEEN)
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"foo": reader, "foo-bar": "def register(ctx):\n    pass\n"},
                              isolation="in_process")
    (home / "plugins/foo/plugin.yaml").write_text(yaml.safe_dump(
        {"name": "foo", "version": "1.0", "requires_plugins": requires}))
    _edit_config(home, lambda config: config.update(terminal={"foo_image": "mine", "foo_bar_image": "theirs"}))
    _edit_config(home, lambda config: config["plugins"].update(enabled=order))
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        assert [key for key, plugin in manager._plugins.items() if plugin.enabled] == order
        assert _context(home, "foo").state.get("seen") == ["mine", "refused"]
    finally:
        manager.unload()


def test_settings_of_plugins_that_share_a_bare_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "browser": {"camofox": {"user_id": "u"}, "firecrawl": {"region": "eu"}},
        "terminal": {"singularity_image": "s.sif", "camofox_image": "c", "whatsapp_cloud_endpoint": "w"}}))

    def read(plugin_id: str, setting: str) -> object:
        ctx = _context(tmp_path, plugin_id.rpartition("/")[2], key=plugin_id)
        try:
            return ctx.policy.host_setting(setting)
        except ValueError:
            return "refused"

    # Alone, each reads its own.
    assert read("camofox", "browser.camofox.user_id") == read("tools/camofox", "browser.camofox.user_id") == "u"
    assert read("singularity", "terminal.singularity_image") == "s.sif"
    _install(tmp_path, "tools/camofox")
    assert read("tools/camofox", "browser.camofox.user_id") == "u"
    _install(tmp_path, "camofox")
    _install(tmp_path, "singularity")
    assert read("camofox", "browser.camofox.user_id") == "u" and read("camofox", "terminal.camofox_image") == "c"
    assert read("singularity", "terminal.singularity_image") == "s.sif"
    assert read("tools/camofox", "browser.camofox.user_id") == read("tools/camofox", "terminal.camofox_image") == "refused"
    assert read("extra/camofox", "browser.camofox.user_id") == "refused"
    # Bundled plugins count before they load, and come first.
    assert read("firecrawl", "browser.firecrawl.region") == "refused"
    assert read("whatsapp", "terminal.whatsapp_cloud_endpoint") == "refused"


def test_settings_fall_back_to_the_declared_legacy_section_and_never_write_it(kit) -> None:
    home, call = kit
    assert call(
        ("settings.get", ["policy.browser"], {}), ("settings.get", ["both"], {}), ("settings.get", ["absent", "d"], {}),
        ("settings.set", ["policy.browser", "allow"], {}), ("settings.get", ["policy.browser"], {}),
        tool=True) == ["deny", "entry", "d", None, "allow"]
    stored = _stored(home)
    assert stored["voice-kit"] == _CONFIG["voice-kit"]
    assert stored["plugins"]["entries"]["voice-kit"]["settings"]["policy"] == {"browser": "allow"}


def test_the_plugins_section_outranks_the_legacy_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("plugins: {demo: {a: 1}}\ndemo: {a: 2, b: 3}\nother: {b: 4}\n")
    declared = _context(tmp_path, "demo", legacy_config_key="demo")
    assert [declared.get_config(key) for key in ("a", "b")] == [1, 3]
    assert _context(tmp_path, "demo").get_config("b") is None
    # A manifest object that skipped the parser still cannot name another section.
    assert _context(tmp_path, "demo", legacy_config_key="other").get_config("b") is None


@pytest.mark.parametrize(("name", "declared", "ok"), [
    ("tunes", "tunes", True), ("tunes", "other", False), ("tunes", "", False), ("tunes", ["tunes"], False),
    ("model", "model", False), ("mcp_servers", "mcp_servers", False), ("telegram", "telegram", False),
    *((name, name, False) for name in (
        "a2a", "a2a_agents", "a2a_served_agents", "bot_peers", "provider_routing", "file_tools", "worktree_sync",
        "buzz", "google_chat", "line", "ntfy", "photon", "teams", "whatsapp_cloud",
        "disk-cleanup", "dashboard_auth")),
])
def test_the_manifest_may_name_only_the_plugins_own_unreserved_section(
    tmp_path: Path, name: str, declared: object, ok: bool,
) -> None:
    folder = tmp_path / name
    folder.mkdir()
    file = folder / "plugin.yaml"
    file.write_text(yaml.safe_dump({"name": name, "version": "1.0", "description": "d", "legacy_config_key": declared}))
    (folder / "__init__.py").write_text("def register(ctx):\n    pass\n")
    manifest = parse_manifest_file(file, folder, "user", "")
    assert (manifest is not None and manifest.legacy_config_key == declared) is ok
    assert [row[1] for row in validate_plugin_dir(folder).checks if row[0] == "legacy config key"] == [ok]


def test_every_bundled_platform_section_is_reserved_without_hiding_typos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    platforms = [path.parent.name for path in Path("plugins/platforms").glob("*/plugin.yaml")]
    assert len(platforms) > 15
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({name: {"token": "S3CRET"} for name in [*platforms, "a2a_agents"]}))
    for name in [*platforms, "a2a_agents"]:
        assert _context(tmp_path, name, legacy_config_key=name).get_config("token") is None, name
    # `hermes config set` still warns about unknown keys below these.
    assert not {"a2a_agents", "file_tools", "line"} & _known_top_level_keys()


def test_a_category_plugin_cannot_take_a_section_by_its_manifest_name(tmp_path: Path) -> None:
    folder = tmp_path / "mine"
    folder.mkdir()
    file = folder / "plugin.yaml"
    file.write_text("name: tunes\nlegacy_config_key: tunes\n")
    assert parse_manifest_file(file, folder, "user", "tts") is None


@pytest.mark.parametrize(("place", "ok"), [
    ("home/plugins/audio/voice_kit", False), ("home/plugins/audio/voice-kit", True),
    ("home/plugins/voice_kit", True), ("checkouts/audio/voice_kit", True),
])
def test_validation_accepts_a_legacy_section_exactly_when_discovery_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, place: str, ok: bool,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    folder = tmp_path / place
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text(yaml.safe_dump(
        {"name": "voice-kit", "version": "1.0", "description": "d", "legacy_config_key": "voice-kit"}))
    (folder / "__init__.py").write_text("def register(ctx):\n    pass\n")
    assert validate_plugin_dir(folder).ok is ok
    monkeypatch.chdir(folder)
    assert [row[1] for row in validate_plugin_dir(Path(".")).checks if row[0] == "legacy config key"] == [ok]
    if place.startswith("home/"):
        assert bool(scan_directory(tmp_path / "home/plugins", "user")) is ok


def test_secrets_change_only_declared_names_nobody_else_owns(kit) -> None:
    home, call = kit
    names = ("KIT_NEEDED", "KIT_KEY", "KIT_EXTRA")
    assert call(*(("secrets.set", [name, "v"], {}) for name in names),
                *(("secrets.get", [name], {}) for name in names), tool=True) == [None] * 3 + ["v"] * 3
    kept = ("OPENAI_API_KEY", "UNDECLARED", *_CORE_READS, *_DENYLISTED, "LAB_NEEDED")
    foreign = ("HTTPS_PROXY", "kit_key", "", *kept)
    (home / ".env").write_text((home / ".env").read_text() + "".join(f"{name}=keep\n" for name in kept))
    before = (home / ".env").read_text()
    assert call(*(("secrets.set", [name, "x"], {}) for name in foreign),
                *(("secrets.delete", [name], {}) for name in foreign), tool=True) == ["ValueError"] * 2 * len(foreign)
    assert (home / ".env").read_text() == before
    assert call(("secrets.delete", ["KIT_KEY"], {}), ("secrets.get", ["KIT_KEY"], {}), ("secrets.delete", ["KIT_KEY"], {}),
                ("secrets.delete", ["KIT_EXTRA"], {}), tool=True) == [None] * 4
    assert (home / ".env").read_text().split() == ["KIT_NEEDED=v", *(f"{name}=keep" for name in kept)]


def test_a_secret_belongs_to_the_plugin_that_requires_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("FOO_TOOL_TOKEN", "SHARED_TOKEN", "BOTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    manifests = {
        "tool-a": {"requires_env": ["FOO_TOOL_TOKEN", "BOTH_TOKEN"], "optional_env": ["SHARED_TOKEN"]},
        "tool-b": {"requires_env": ["BOTH_TOKEN"], "optional_env": ["foo_tool_token", "FOO_TOOL_TOKEN", "SHARED_TOKEN"]},
    }
    for key, manifest in manifests.items():
        _install(tmp_path, key, **manifest)
    tool_a, tool_b = (_context(tmp_path, key, **manifest) for key, manifest in manifests.items())
    tool_a.set_declared_secret("FOO_TOOL_TOKEN", "a")
    for name in ("FOO_TOOL_TOKEN", "foo_tool_token", "BOTH_TOKEN"):
        with pytest.raises(ValueError, match="plugin 'tool-a' requires"):
            tool_b.set_declared_secret(name, "b")
        with pytest.raises(ValueError, match="plugin 'tool-a' requires"):
            tool_b.delete_declared_secret(name)
    with pytest.raises(ValueError, match="plugin 'tool-b' requires"):
        tool_a.set_declared_secret("BOTH_TOKEN", "a")
    # Optional for both: shared.
    tool_a.set_declared_secret("SHARED_TOKEN", "a")
    tool_b.set_declared_secret("SHARED_TOKEN", "b")
    assert (tmp_path / ".env").read_text().split() == ["FOO_TOOL_TOKEN=a", "SHARED_TOKEN=b"]


def test_a_required_schema_secret_is_claimed_like_requires_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    schema = {"named": {"type": "secret", "required": True, "env": "PORTABLE_TOKEN"},
              "api_key": {"secret": True, "required": True},  # stored as <PLUGIN>_<KEY>
              "spare": {"type": "secret", "env": "SPARE_TOKEN"},
              "plain": {"type": "str", "required": True, "env": "PLAIN_NAME"}}
    folder = tmp_path / "plugins/portable-demo"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text(json.dumps({
        "$schema": PLUGIN_SCHEMA_V1, "name": "portable-demo",
        "extensions": {"com.nousresearch.hermes": {"config_schema": schema}}}))
    _install(tmp_path, "native-demo", config_schema={"key": {"type": "secret", "required": True, "env": "NATIVE_TOKEN"}})
    claimed = {"PORTABLE_TOKEN": "portable-demo", "PORTABLE_DEMO_API_KEY": "portable-demo", "NATIVE_TOKEN": "native-demo"}
    free = ("SPARE_TOKEN", "PLAIN_NAME")
    for name in (*claimed, *free):
        monkeypatch.delenv(name, raising=False)
    kept = "".join(f"{name}=keep\n" for name in claimed)
    (tmp_path / ".env").write_text(kept)
    ctx = _context(tmp_path, "other", optional_env=[*claimed, *free])
    for name, owner in claimed.items():
        with pytest.raises(ValueError, match=f"plugin '{owner}' requires"):
            ctx.set_declared_secret(name, "x")
        with pytest.raises(ValueError, match=f"plugin '{owner}' requires"):
            ctx.delete_declared_secret(name)
    assert (tmp_path / ".env").read_text() == kept
    for name in free:
        ctx.set_declared_secret(name, "x")
        ctx.delete_declared_secret(name)


def test_core_reads_leave_catalog_plugins_their_own_names() -> None:
    left_core = {name for feature in LEFT_CORE for name in (*feature.secret_env, *feature.private_env)}
    assert not UNDECLARED_ENV_NAMES & left_core
    assert all(is_env_owned_elsewhere(name, None) for name in ("GH_TOKEN", "SLACK_REACTIONS", "gh_token"))
    assert not any(is_env_owned_elsewhere(name, None) for name in ("HERMES_ACME_PLUGIN_KEY", "ACME_TOKEN", "ACME_TOKEN_2"))


def test_deleting_a_secret_leaves_a_value_env_never_held(kit, monkeypatch: pytest.MonkeyPatch) -> None:
    home, call = kit
    forget = ("secrets.delete", ["KIT_KEY"], {}), ("secrets.get", ["KIT_KEY"], {})
    monkeypatch.setenv("KIT_KEY", "shell")
    assert not (home / ".env").exists()
    assert call(*forget) == [None, "shell"]
    (home / ".env").write_text("OTHER=1\n")
    assert call(*forget) == [None, "shell"]
    assert os.environ["KIT_KEY"] == "shell" and (home / ".env").read_text() == "OTHER=1\n"
    # A stored value goes from the file and from the running process.
    assert call(("secrets.set", ["KIT_KEY", "stored"], {}), *forget) == [None, None, None]
    assert "KIT_KEY" not in os.environ and "KIT_KEY" not in (home / ".env").read_text()


def test_deleting_a_secret_leaves_a_scoped_value_env_never_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.secret_scope import reset_secret_scope, set_secret_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("KIT_KEY", "launch")
    ctx = _context(tmp_path, "demo", optional_env=["KIT_KEY"])
    token = set_secret_scope({"KIT_KEY": "scoped"})
    try:
        ctx.delete_declared_secret("KIT_KEY")
        assert ctx.declared_secret("KIT_KEY") == "scoped"
        ctx.set_declared_secret("KIT_KEY", "stored")
        ctx.delete_declared_secret("KIT_KEY")
        assert ctx.declared_secret("KIT_KEY") is None
    finally:
        reset_secret_scope(token)


def test_other_callers_still_clear_an_exported_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("KIT_KEY", "shell")
    assert remove_env_value("KIT_KEY") is False
    assert "KIT_KEY" not in os.environ


def test_an_administrators_secret_cannot_be_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / ".env").write_text("KIT_KEY=pinned\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (tmp_path / ".env").write_text("KIT_KEY=mine\n")
    with pytest.raises(ValueError, match="KIT_KEY"):
        _context(tmp_path, "demo", optional_env=["KIT_KEY"]).delete_declared_secret("KIT_KEY")
    assert (tmp_path / ".env").read_text() == "KIT_KEY=mine\n"


def test_fake_secrets_delete_follows_the_same_rules() -> None:
    secrets = FakeSecrets({"KIT_KEY": "v"}, declared={"KIT_KEY", "PATH"})
    secrets.delete("KIT_KEY")
    secrets.delete("KIT_KEY")
    assert secrets.get("KIT_KEY") is None
    for name, words in (("PATH", "reserved"), ("OTHER", "not declared")):
        with pytest.raises(ValueError, match=words):
            secrets.delete(name)


def test_transcription_settings_come_from_the_stt_section(kit) -> None:
    _, call = kit
    assert call(("settings.provider", ["transcription", "voice-kit", "model"], {}),
                ("settings.provider", ["tts", "voice-kit", "model"], {}), tool=True) == ["s1", "t1"]


_SELECTIONS = {"tts": ("tts", "provider"), "transcription": ("stt", "provider"), "web": ("web", "backend"),
               "browser": ("browser", "cloud_provider")}


def test_a_command_selects_and_edits_only_the_plugins_own_providers(kit) -> None:
    home, call = kit
    assert call(*(("backends.selected", [family], {}) for family in _SELECTIONS)) == ["nous", "", "exa", "acme"]
    session_cloud._cached_providers[(str(home), "stale")] = None
    for family, (section, key) in _SELECTIONS.items():
        assert call(("backends.select", [family, "voice-kit"], {}), ("backends.selected", [family], {}),
                    ("backends.update_config", ["voice-kit", {"speed": 2}], {"family": family}),
                    ("backends.config", ["voice-kit"], {"family": family})) == [
            None, "voice-kit", None, {**_CONFIG[section].get("voice-kit", {}), "speed": 2}]
        assert _stored(home)[section][key] == "voice-kit"
    assert (str(home), "stale") not in session_cloud._cached_providers
    stored = _stored(home)
    assert "use_gateway" not in stored["tts"]
    assert stored["tts"]["rival"] == {"voice": "x"} and stored["web"]["extract_backend"] == "exa"

    # `providers` is a registered name, but `tts.providers` holds the user's own commands.
    for name in ("rival", "providers", "provider", "absent", ""):
        assert call(("backends.config", [name], {"family": "tts"}), ("backends.select", ["tts", name], {}),
                    ("backends.update_config", [name, {"a": 1}], {"family": "tts"})) == ["ValueError"] * 3, name
    assert call(("backends.select", ["terminal", "voice-kit"], {}), ("backends.selected", ["terminal"], {}),
                ("backends.list", ["tts"], {}), ("backends.section", ["tts"], {}),
                ("backends.select", ["tts", "voice-kit"], {"now": True})) == ["ValueError"] * 5
    assert _stored(home) == stored


def test_an_unavailable_provider_never_replaces_a_working_selection(kit) -> None:
    home, call = kit
    for family in _SELECTIONS:
        assert call(("backends.select", [family, "voice-kit"], {})) == [None]
        before = (home / "config.yaml").read_bytes()
        for name in ("offline", "raising"):
            assert call(("backends.select", [family, name], {}),
                        ("backends.update_config", [name, {"a": 1}], {"family": family, "select": True}),
                        ) == ["ValueError"] * 2, (family, name)
        assert (home / "config.yaml").read_bytes() == before
        # Its settings stay editable, so it can be set up first.
        assert call(("backends.update_config", ["offline", {"a": 1}], {"family": family}),
                    ("backends.selected", [family], {})) == [None, "voice-kit"]
    # A web provider's free tier runs without a key.
    assert call(("backends.select", ["web", "keyless"], {}), ("backends.selected", ["web"], {})) == [None, "keyless"]


def test_a_tool_call_cannot_select_but_may_edit_its_own_block(kit) -> None:
    home, call = kit
    for family, (section, _) in _SELECTIONS.items():
        before = _stored(home)
        assert call(("backends.select", [family, "voice-kit"], {}),
                    ("backends.update_config", ["voice-kit", {"speed": 2}], {"family": family, "select": True}),
                    tool=True) == ["PermissionError"] * 2
        assert _stored(home) == before
        assert call(("backends.update_config", ["voice-kit", {"speed": 2}], {"family": family}), tool=True) == [None]
        assert _stored(home)[section]["voice-kit"]["speed"] == 2
    # Delegation keeps its own rule.
    assert call(("backends.select", ["delegation", "routes"], {}), tool=True) == [None]


@pytest.mark.parametrize("kit", ["host"], indirect=True)
@pytest.mark.parametrize("how", ["thread", "late"])
def test_a_hosted_thread_or_late_callback_cannot_select(kit, tmp_path: Path, how: str) -> None:
    home, call = kit
    steps = [step for family in _SELECTIONS for step in (
        ["backends.select", [family, "voice-kit"], {}],
        ["backends.release", [family, "voice-kit"], {}],
        ["backends.update_config", ["voice-kit", {"speed": 2}], {"family": family, "select": True}])]
    rest = [["backends.update_config", ["voice-kit", {"speed": 3}], {"family": "tts"}],
            ["backends.select", ["delegation", "routes"], {}]]
    before, out = _stored(home), tmp_path / f"answers.{how}"
    handle_function_call("kit_tool", {"steps": json.dumps(steps + rest), "how": str(out)})
    out.with_suffix(".go").touch()  # the tool has returned; only now does the late one call back
    wait_until(out.exists, timeout=30, what=f"the {how} callback's answers")
    assert json.loads(out.read_text())[1:] == ["PermissionError"] * len(steps) + [None, None]
    stored = _stored(home)
    assert stored["tts"].pop("voice-kit") == {"model": "t1", "speed": 3}
    before["tts"].pop("voice-kit")
    assert all(stored[section] == before[section] for section, _ in _SELECTIONS.values())
    # The user's own command still may.
    assert call(("backends.select", ["tts", "voice-kit"], {}), ("backends.selected", ["tts"], {})) == [None, "voice-kit"]


_PICKER = """
import pathlib, sys
from hermes_sdk.providers import TTSProvider
from tests.waiting import async_wait_until

class Voice(TTSProvider):
    name = "picker"
    def synthesize(self, text, output_path, **kwargs):
        return output_path

def register(ctx):
    root = pathlib.Path(__file__).parent
    ctx.register_tts_provider(Voice())
    def pick():
        try:
            ctx.backends.select("tts", "picker")
            return "ok"
        except PermissionError:
            return "refused"
    sys.modules["picker_common"] = sys.modules[__name__]
    globals()["pick"] = pick
    async def soon():
        return pick()
    async def late():
        await async_wait_until((root / "go").exists, timeout=30, what="the command to return")
        (root / "tmp").write_text(pick())
        (root / "tmp").replace(root / "answer")
    def command(args):
        if args == "late":
            ctx.spawn_task(late())
            return "scheduled"
        return ctx.spawn_task(soon()).result(20) if args == "task" else pick()
    ctx.register_command("picker", command)
"""
_PICKER_API = """
from fastapi import APIRouter
from picker_common import pick

router = APIRouter()

@router.post("/pick")
async def choose():
    return pick()
"""


def test_a_users_action_on_a_fresh_thread_may_select(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A new thread's context is empty, which is still a caller."""
    home = _home_with_plugins(tmp_path, monkeypatch, {"picker": _PICKER})
    root = home / "plugins/picker"
    (root / "dashboard").mkdir()
    (root / "dashboard/plugin_api.py").write_text(_PICKER_API)
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    host, handler = manager._plugin_host(), plugins.get_plugin_command_handler("picker")

    def command(args: str) -> str:
        return invoke_plugin_command(handler, args, session_id="s", session_key="sk", platform="cli", source="cli")

    def dashboard() -> str:
        response = asyncio.run(run_hosted_request(home, "picker", lambda timeout: host.asgi_request(
            "picker", str(root / "dashboard"), "plugin_api.py", "POST", "/pick", "", [], b"", timeout=timeout)))
        return json.loads(response.body)

    try:
        assert not manager.failed_loads()
        for action in (lambda: command("now"), lambda: command("task"), dashboard):
            _edit_config(home, lambda config: config.update(tts={"provider": "edge"}))
            assert contextvars.Context().run(action) == "ok"
            assert _stored(home)["tts"]["provider"] == "picker"
        # A task that outlives the action has no caller left.
        _edit_config(home, lambda config: config.update(tts={"provider": "edge"}))
        assert contextvars.Context().run(command, "late") == "scheduled"
        (root / "go").touch()
        wait_until((root / "answer").exists, timeout=30, what="the late task's answer")
        assert (root / "answer").read_text() == "refused"
        assert _stored(home)["tts"]["provider"] == "edge"
    finally:
        manager.unload()
        host.shutdown()


def test_a_models_turn_cannot_select_outside_its_tool_calls_either(kit) -> None:
    _, call = kit
    agent = SimpleNamespace()  # held here: the turn keeps only a weak reference
    with bind_subagent_parent(agent):
        assert call(("backends.select", ["tts", "voice-kit"], {})) == ["PermissionError"]


def test_settings_and_selection_are_saved_together_and_retried_on_a_race(kit) -> None:
    home, call = kit
    assert call(("backends.update_config", ["voice-kit", {"voice": "v"}, {"other": 1}], {"family": "tts", "select": True}),
                ("backends.update_config", ["routes", {"a": 1}], {"select": True}),
                ("backends.update_config", ["broken", {"a": 1}], {"select": True}),
                ("backends.section", ["delegation"], {})) == [
        None, None, "ValueError",
        {"backend": "routes", "base_url": "https://d.example/v1", "backends": {"routes": {"a": 1}}}]
    stored = _stored(home)
    assert stored["tts"]["provider"] == "voice-kit"
    assert stored["tts"]["voice-kit"] == {"model": "t1", "other": 1, "voice": "v"}
    assert stored["delegation"]["backends"] == {"routes": {"a": 1}}


def test_managed_values_refuse_the_change(kit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, call = kit
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("tts: {provider: edge, voice-kit: {model: pinned}}\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    before = _stored(home)
    assert call(("backends.select", ["tts", "voice-kit"], {}),
                ("backends.update_config", ["voice-kit", {"voice": "v"}], {"family": "tts", "select": True}),
                ("backends.update_config", ["voice-kit", {"model": "m"}], {"family": "tts"})) == ["PermissionError"] * 3
    assert _stored(home) == before
    assert call(("backends.update_config", ["voice-kit", {"voice": "v"}], {"family": "tts"})) == [None]
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    assert call(("backends.select", ["web", "voice-kit"], {})) == ["PermissionError"]


def test_effective_settings_carry_the_administrators_pins(
    kit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, call = kit
    mine = {"model": "mine", "voice": "${KIT_KEY}", "aliases": {"a": "1", "b": "2"}}
    pins = {"model": "pinned", "speed": 2, "style": "${KIT_KEY}", "aliases": {"b": "9"}}
    merged = {"model": "pinned", "voice": "${KIT_KEY}", "speed": 2, "style": "${KIT_KEY}", "aliases": {"a": "1", "b": "9"}}
    blocks = {**{family: (section, "voice-kit") for family, (section, _) in _SELECTIONS.items()},
              "delegation": ("delegation", "routes")}

    def config(settings: dict) -> dict:
        block = json.dumps(settings)  # one copy each, or the file would hold YAML aliases
        return {section: {"backends": {name: json.loads(block)}} if section == "delegation" else {name: json.loads(block)}
                for section, name in blocks.values()}

    def read(effective: bool, tool: bool = False) -> list:
        options = {"effective": True} if effective else {}
        return call(*(("backends.config", [name], {"family": family, **options})
                      for family, (_, name) in blocks.items()), tool=tool)

    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("KIT_KEY", "S3CRET")
    _edit_config(home, lambda stored: stored.update(config(mine)))
    assert read(True) == [mine] * 5  # nothing is pinned
    (managed / "config.yaml").write_text(yaml.safe_dump(config(pins)))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    for tool in (False, True):
        assert read(False, tool) == [mine] * 5
        assert read(True, tool) == [merged] * 5
    assert call(("backends.config", ["rival"], {"family": "tts", "effective": True})) == ["ValueError"]

    # An edit starts from the user's own block, so no pin is copied into their file.
    assert call(("backends.update_config", ["voice-kit", {"voice": "v"}], {"family": "tts"})) == [None]
    assert _stored(home)["tts"]["voice-kit"] == {**mine, "voice": "v"}
    _edit_config(home, lambda stored: stored["tts"].pop("voice-kit"))
    assert call(("backends.config", ["voice-kit"], {"family": "tts"}),
                ("backends.config", ["voice-kit"], {"family": "tts", "effective": True})) == [{}, pins]


def test_effective_settings_come_from_the_owning_profile_and_survive_a_torn_file(kit, tmp_path: Path) -> None:
    home, call = kit
    read = ("backends.config", ["voice-kit"], {"family": "tts", "effective": True})
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.yaml").write_text("tts: {voice-kit: {model: other}}\n")
    token = set_hermes_home_override(str(other))
    try:
        assert call(read) == [{"model": "t1"}]
    finally:
        reset_hermes_home_override(token)
    # Like Hermes' own reads, a file caught mid-write answers its last good content.
    (home / "config.yaml").write_text("tts: {voice-kit: {model: ")
    assert call(read) == [{"model": "t1"}]


def test_effective_settings_leave_out_an_ignored_user_config(
    kit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, call = kit
    raw, effective = (("backends.config", ["voice-kit"], {"family": "tts", **more}) for more in ({}, {"effective": True}))
    monkeypatch.setenv("KIT_KEY", "S3CRET")
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert call(raw, effective) == [{"model": "t1"}, {}]
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("tts: {voice-kit: {style: '${KIT_KEY}'}}\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert call(raw, effective) == [{"model": "t1"}, {"style": "${KIT_KEY}"}]


@pytest.mark.parametrize("ignored", [False, True])
def test_effective_settings_follow_the_file_inside_a_managed_worker(
    kit, monkeypatch: pytest.MonkeyPatch, ignored: bool,
) -> None:
    _, call = kit
    raw, effective = (("backends.config", ["voice-kit"], {"family": "tts", **more}) for more in ({}, {"effective": True}))
    frozen = {"model": "frozen"}
    monkeypatch.setattr(safe_worker_policy, "_policy", safe_worker_policy._SafeWorkerPolicy(
        os.getpid(), False, ignored, json.dumps({"tts": {"voice-kit": frozen}})))
    saved = {"model": "t1", "voice": "${KIT_KEY}"}
    edit = "backends.update_config", ["voice-kit", {"voice": "${KIT_KEY}"}], {"family": "tts"}
    # A worker that ignores the user's config keeps to the settings it was started with.
    assert call(edit, raw, effective) == [None, saved, frozen if ignored else saved]


def _select_both_ways(family: str, name: str = "voice-kit") -> list[tuple]:
    return [("backends.select", [family, name], {}),
            ("backends.update_config", [name, {"speed": 2}], {"family": family, "select": True})]


@pytest.mark.parametrize("managed_tts", ["provider: edge", "use_gateway: true"])
def test_a_pin_refuses_a_choice_the_users_file_already_makes(
    kit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, managed_tts: str,
) -> None:
    home, call = kit
    managed = tmp_path / "managed"
    managed.mkdir()
    pins = managed / "config.yaml"
    pins.write_text(f"tts: {{{managed_tts}}}\n")
    _edit_config(home, lambda config: config.update(tts={"provider": "voice-kit"}))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    before = (home / "config.yaml").read_bytes()
    assert call(*_select_both_ways("tts")) == ["PermissionError"] * 2
    assert (home / "config.yaml").read_bytes() == before
    # A pin that agrees, or one that turns the gateway off, changes nothing.
    for harmless in ("use_gateway: false", "provider: voice-kit"):
        pins.write_text(f"tts: {{{harmless}}}\n")
        assert call(*_select_both_ways("tts")) == [None, None], harmless


@pytest.mark.parametrize(("family", "name", "section", "extra"), [
    ("tts", "voice-kit", "tts", {"providers": {"voice-kit": {"command": "say"}}}),
    ("tts", "voice-kit", "tts", {"voice-kit": {"type": "command", "command": "say"}}),
    ("transcription", "voice-kit", "stt", {"providers": {"voice-kit": {"command": "hear"}}}),
    ("tts", "voice-kit", "tts", {"providers": {"voice-kit": {"type": "${KIT_REF}", "command": "say"}}}),
    ("transcription", "voice-kit", "stt", {"providers": {"voice-kit": {"type": "${KIT_REF}", "command": "hear"}}}),
    ("browser", "local", "browser", {}),
    ("browser", "Loud", "browser", {}),
    ("browser", "voice-kit", "browser", {"cdp_url": "http://127.0.0.1:9222"}),
    ("web", "voice-kit", "web", {"search_backend": "exa"}),
])
def test_a_choice_that_would_run_something_else_is_refused(
    kit, monkeypatch: pytest.MonkeyPatch, family: str, name: str, section: str, extra: dict,
) -> None:
    home, call = kit
    monkeypatch.setenv("KIT_REF", "command")
    _edit_config(home, lambda config: config[section].update(extra))
    before = (home / "config.yaml").read_bytes()
    assert call(*_select_both_ways(family, name)) == ["ValueError"] * 2
    assert (home / "config.yaml").read_bytes() == before


def test_a_choice_is_judged_by_expanded_values_and_saved_as_written(kit, monkeypatch: pytest.MonkeyPatch) -> None:
    home, call = kit
    monkeypatch.setenv("KIT_REF", "voice-kit")
    monkeypatch.setenv("KIT_MODEL", "expanded")
    _edit_config(home, lambda config: config["web"].update(search_backend="${KIT_REF}", note="${KIT_MODEL}"))
    assert call(*_select_both_ways("web")) == [None, None]
    assert _stored(home)["web"] == {"backend": "voice-kit", "search_backend": "${KIT_REF}", "extract_backend": "exa",
                                    "note": "${KIT_MODEL}", "voice-kit": {"speed": 2}}


def test_an_edit_cannot_turn_the_selected_provider_into_a_command(kit) -> None:
    home, call = kit
    before = (home / "config.yaml").read_bytes()
    assert call(("backends.update_config", ["voice-kit", {"command": "say"}], {"family": "tts", "select": True})) == [
        "ValueError"]
    assert (home / "config.yaml").read_bytes() == before


def test_a_remote_lock_refuses_settings_and_selection_together(kit, monkeypatch: pytest.MonkeyPatch) -> None:
    home, call = kit
    with StubPlane() as plane:
        plane.home = home
        plane.upper = {"tts": {"provider": "edge"}}
        plane.upper_locks = [{"path": "tts.provider", "level": "tenant"}]
        plane.profile("default").update(values={key: value for key, value in _stored(home).items() if key != "tts"}, version=1)
        for key, value in remote_env(plane).items():
            monkeypatch.setenv(key, value)

        def reset() -> None:
            remote._reset_for_tests()
            remote_credentials._IDP_CACHE.clear()

        reset()
        try:
            assert call(*_select_both_ways("tts")) == ["PermissionError"] * 2
            assert plane.patches() == []
            # The block alone, and another family, are not locked.
            assert call(("backends.update_config", ["voice-kit", {"speed": 2}], {"family": "tts"}),
                        *_select_both_ways("transcription")) == [None] * 3
            values = plane.profile("default")["values"]
            assert values["tts"] == {"voice-kit": {"speed": 2}} and values["stt"]["provider"] == "voice-kit"
        finally:
            for key in remote_env(plane):
                monkeypatch.delenv(key)
            reset()


def _pin(name: str, *capabilities: str, **extra) -> tuple:
    return "backends.select", ["web", name], {"capabilities": list(capabilities), **extra}


def test_web_capabilities_are_chosen_one_by_one(kit) -> None:
    home, call = kit
    before = _stored(home)
    assert call(_pin("reader", "search")) == [None]
    assert _stored(home) == {**before, "web": {**before["web"], "search_backend": "reader"}}
    assert (_get_search_backend(), _get_extract_backend()) == ("reader", "exa")
    # Both named elsewhere refuses a plain choice, and is what the per-capability one replaces.
    _edit_config(home, lambda config: config["web"].update(search_backend="exa", use_gateway=True))
    assert call(("backends.select", ["web", "reader"], {}), _pin("reader", "search", "extract")) == ["ValueError", None]
    assert _stored(home)["web"] == {"backend": "exa", "search_backend": "reader", "extract_backend": "reader",
                                    "use_gateway": True}
    assert (_get_search_backend(), _get_extract_backend()) == ("reader", "reader")
    # A search-only provider takes search and leaves extract alone.
    assert call(_pin("voice-kit", "extract", "search")) == [None]
    assert (_get_search_backend(), _get_extract_backend()) == ("voice-kit", "reader")


def test_a_capability_choice_keeps_the_rules_of_select(kit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, call = kit
    before = (home / "config.yaml").read_bytes()
    assert call(_pin("reader"), _pin("reader", "crawl"), _pin("voice-kit", "extract"), _pin("neither", "search"),
                _pin("offline", "search"), _pin("absent", "search"), _pin("reader", "search", now=True),
                ("backends.select", ["web", "reader"], {"capabilities": "search"}),
                ("backends.select", ["tts", "voice-kit"], {"capabilities": ["search"]}),
                ("backends.select", ["delegation", "routes"], {"capabilities": ["search"]})) == ["ValueError"] * 10
    assert call(_pin("reader", "search"), tool=True) == ["PermissionError"]
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("web: {extract_backend: exa}\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert call(_pin("reader", "search", "extract")) == ["PermissionError"]
    assert (home / "config.yaml").read_bytes() == before
    assert call(_pin("reader", "search")) == [None]


def test_release_clears_only_the_plugins_own_choice(kit) -> None:
    home, call = kit
    before = (home / "config.yaml").read_bytes()
    for family in (*_SELECTIONS, "delegation"):
        name = "routes" if family == "delegation" else "voice-kit"
        assert call(("backends.release", [family, name], {})) == [False], family
    assert call(("backends.release", ["tts", "rival"], {}), ("backends.release", ["terminal", "voice-kit"], {})) == [
        "ValueError"] * 2
    assert (home / "config.yaml").read_bytes() == before
    for family, (section, key) in _SELECTIONS.items():
        assert call(("backends.select", [family, "voice-kit"], {})) == [None]
        chosen = _stored(home)
        session_cloud._cached_providers[(str(home), "stale")] = None
        assert call(*[("backends.release", [family, "voice-kit"], {})] * 2, ("backends.selected", [family], {})) == [
            True, False, ""]
        assert chosen[section].pop(key) == "voice-kit"
        assert _stored(home) == chosen
    assert (str(home), "stale") not in session_cloud._cached_providers
    assert call(("backends.select", ["delegation", "routes"], {}), ("backends.release", ["delegation", "routes"], {}),
                ("backends.selected", ["delegation"], {})) == [None, True, "default"]


def test_release_reaches_every_web_key_that_names_the_backend(kit, monkeypatch: pytest.MonkeyPatch) -> None:
    home, call = kit
    release = "backends.release", ["web", "voice-kit"], {}
    monkeypatch.setenv("KIT_REF", "voice-kit")
    _edit_config(home, lambda config: config.update(web={
        "backend": "Voice-Kit", "search_backend": "${KIT_REF}", "extract_backend": "exa", "voice-kit": {"speed": 2}}))
    assert call(release) == [True]
    assert _stored(home)["web"] == {"extract_backend": "exa", "voice-kit": {"speed": 2}}
    _edit_config(home, lambda config: config.update(web={"backend": "exa", "extract_backend": "voice-kit"}))
    assert call(release) == [True]
    assert _stored(home)["web"] == {"backend": "exa"}


@pytest.mark.parametrize(("family", "name", "section", "choice"), [
    ("browser", "local", "browser", {"cloud_provider": "local"}),
    ("tts", "voice-kit", "tts", {"provider": "voice-kit", "providers": {"voice-kit": {"command": "say"}}}),
    ("transcription", "voice-kit", "stt", {"provider": "voice-kit", "providers": {"voice-kit": {"command": "hear"}}}),
])
def test_release_preserves_a_different_provider_with_the_same_name(kit, family, name, section, choice) -> None:
    home, call = kit
    _edit_config(home, lambda config: config.update({section: choice}))
    before = (home / "config.yaml").read_bytes()
    assert call(("backends.select", [family, name], {})) == ["ValueError"]
    assert call(("backends.release", [family, name], {})) == [False]
    assert (home / "config.yaml").read_bytes() == before


def test_a_backend_that_stopped_working_can_still_be_released(kit) -> None:
    home, call = kit
    # Settings that outrank the choice do not make it another provider's.
    _edit_config(home, lambda config: (config["browser"].update(cdp_url="http://127.0.0.1:9222"),
                                       config["web"].update(search_backend="exa", extract_backend="exa")))
    for family, (section, key) in _SELECTIONS.items():
        _edit_config(home, lambda config, section=section, key=key: config[section].update({key: "offline"}))
        assert call(("backends.release", [family, "offline"], {})) == [True], family
        assert key not in _stored(home)[section]


@pytest.mark.parametrize("mine", [True, False], ids=["file", "pin-only"])
def test_release_is_the_users_action_and_respects_pins(
    kit, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mine: bool,
) -> None:
    home, call = kit
    release = [("backends.release", [family, "voice-kit"], {}) for family in _SELECTIONS]
    if mine:
        for section, key in _SELECTIONS.values():
            _edit_config(home, lambda config, section=section, key=key: config[section].update({key: "voice-kit"}))
    before = (home / "config.yaml").read_bytes()
    assert call(*release, tool=True) == ["PermissionError"] * 4
    managed = tmp_path / "managed"
    managed.mkdir()
    pins = {section: {key: "voice-kit"} for section, key in _SELECTIONS.values()}
    (managed / "config.yaml").write_text(yaml.safe_dump(pins))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert call(*release) == ["PermissionError"] * 4
    assert (home / "config.yaml").read_bytes() == before


@pytest.mark.parametrize("locks", [[], [{"path": "tts.provider", "level": "tenant"}]], ids=["inherited", "locked"])
def test_release_of_a_choice_remote_config_supplies(kit, monkeypatch: pytest.MonkeyPatch, locks: list) -> None:
    home, call = kit
    with StubPlane() as plane:
        plane.home = home
        plane.upper = {"tts": {"provider": "voice-kit"}, "browser": {"cloud_provider": "voice-kit"}}
        plane.upper_locks = locks
        values = {key: value for key, value in _stored(home).items() if key not in ("tts", "browser")}
        plane.profile("default").update(values=values, version=1)
        for key, value in remote_env(plane).items():
            monkeypatch.setenv(key, value)

        def reset() -> None:
            remote._reset_for_tests()
            remote_credentials._IDP_CACHE.clear()

        reset()
        try:
            answers = call(("backends.release", ["tts", "voice-kit"], {}), ("backends.selected", ["tts"], {}))
            assert answers == (["PermissionError", "voice-kit"] if locks else [True, ""])
            assert call(("backends.release", ["browser", "voice-kit"], {})) == [True]
            assert session_cloud.browser_section()["cloud_provider"] is None
            monkeypatch.setattr(session_cloud, "_autodetect_provider", lambda: pytest.fail("null selects local"))
            assert session_cloud.get_cloud_provider() is None
        finally:
            for key in remote_env(plane):
                monkeypatch.delenv(key)
            reset()


@pytest.mark.parametrize(("url", "public"), [
    ("https://h.example:8/v1", "https://h.example:8/v1"), ("https://u:p@h.example/v1?key=k#f", "https://h.example/v1"),
    ("", ""), ("user:pass@h.example/v1", None), ("https://u:p/w@h.example", None), ("https://u:p#w@h.example", None),
    ("http://[bad", None), (3, None),
])
def test_public_url_drops_what_can_hold_a_credential(url: object, public: str | None) -> None:
    assert _public_url(url) == public


@pytest.mark.parametrize(("url", "listed"), [
    ("https://u:***@h.example:8/v1?key=k#f", "https://h.example:8/v1"), ("", ""), (None, ""), ("h.example/v1", ""),
    ("http://[bad", ""), ("https://u:p/w@h.example", ""),
])
def test_a_custom_providers_address_is_listed_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: object, listed: str,
) -> None:
    models = HostModels(lambda: tmp_path)
    monkeypatch.setattr(models, "_rows", lambda *route: [{"slug": "mine", "is_user_defined": True, "api_url": url}])
    assert [row.base_url for row in models.providers()] == [listed]
