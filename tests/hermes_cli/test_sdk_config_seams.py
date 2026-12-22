"""Host settings, a plugin's legacy config section, its secrets and its own provider blocks, in both loaders."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from agent.subagent_lifecycle import bind_subagent_parent
from browser import session_cloud
from hermes_cli import plugins
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from hermes_cli.plugin_sdk.adapters import _public_url
from hermes_cli.plugin_sdk.policy import HOST_SETTINGS
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins_context import PluginContext
from hermes_cli.plugins_discovery import scan_directory
from hermes_cli.plugins_manifest import parse_manifest_file
from hermes_sdk.testing import FakeSecrets
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

# One entry runs `[method path, args, kwargs]` steps, so the tool and the command try exactly the same calls.
_KIT = """
import json, os
from hermes_sdk import CommandContext, Plugin, ToolCall
from hermes_sdk.providers import BrowserProvider, DelegationProvider, TranscriptionProvider, TTSProvider, WebSearchProvider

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

def refuses(self):
    return False

def raises(self):
    raise RuntimeError("no key")

plugin = Plugin()
for provider in (Voice(), Shadow(), Ears(), Search(), Keyless(), Pages(), Routes(), Broken()):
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
def kit_tool(ctx: ToolCall, steps: str):
    return run(ctx.services, steps)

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
                 "voice_kit_pro_image": "other", "docker_image": "d", "rival_image": "r"},
    "browser": {"cloud_provider": "acme", "command_timeout": 41, "cdp_url": "wss://x/?apiKey=S3CRET",
                "voice-kit": {"user_id": "u1", "token": "S3CRET"}, "camofox": {"user_id": "u2"}},
    "web": {"backend": "exa", "search_backend": "exa"},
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
            "entries": {"voice-kit": {"settings": {"both": "entry"}}}}


@pytest.fixture(params=["in_process", "host"])
def kit(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mode = request.param
    home = _home_with_plugins(tmp_path, monkeypatch, {"voice-kit": _KIT, "voice-kit-pro": _RIVAL}, isolation=mode)
    (home / "plugins/voice-kit/plugin.yaml").write_text(yaml.safe_dump({
        "name": "voice-kit", "version": "1.0", "legacy_config_key": "voice-kit", "requires_env": ["KIT_NEEDED"],
        "optional_env": ["KIT_KEY", {"name": "KIT_EXTRA"}, "HTTPS_PROXY", "OPENAI_API_KEY"]}))
    (home / "config.yaml").write_text(yaml.safe_dump({**_CONFIG, "plugins": _settings(mode)}))
    for name in ("KIT_NEEDED", "KIT_KEY", "KIT_EXTRA"):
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


def test_host_settings_read_only_listed_and_own_non_secret_keys(kit) -> None:
    _, call = kit

    def read(*keys: str) -> list:
        return call(*(("host_settings.get", [key], {}) for key in keys), tool=True)

    assert read("display.language", "terminal.cwd", "terminal.home_mode", "browser.cloud_provider",
                "browser.command_timeout", "web.backend", "gateway.trust_env", "gateway.max_inbound_media_bytes",
                "voice.silence_threshold", "voice.voice_chat_mode", "auxiliary.vision.model",
                "auxiliary.vision.base_url", "browser.snapshot_threshold") == [
        "pl", "/work", "profile", "acme", 41, "exa", False, 134217728, 200, "auto", "m", "https://v.example/v1", None]
    assert read("terminal.voice_kit_image", "terminal.voice_kit_unset", "browser.voice-kit.user_id") == ["img", None, "u1"]
    refused = ["terminal.voice_kit_api_key", "terminal.voice_kit_pro_image", "terminal.voice_kit_", "terminal.rival_image",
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
    ("docker", "terminal.docker_image"), ("ssh", "terminal.ssh_host"), ("sandbox", "terminal.sandbox_dir"),
    ("camofox", "browser.cdp_url"), ("dialog", "terminal.dialog.x"),
])
def test_a_plugin_named_after_a_core_prefix_reads_no_core_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, key: str,
) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="cannot read the host setting"):
        _context(tmp_path, name).policy.host_setting(key)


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
    foreign = ("UNDECLARED", "HTTPS_PROXY", "OPENAI_API_KEY", "kit_key", "")
    (home / ".env").write_text((home / ".env").read_text() + "OPENAI_API_KEY=keep\nUNDECLARED=keep\n")
    before = (home / ".env").read_text()
    assert call(*(("secrets.set", [name, "x"], {}) for name in foreign),
                *(("secrets.delete", [name], {}) for name in foreign), tool=True) == ["ValueError"] * 10
    assert (home / ".env").read_text() == before
    assert call(("secrets.delete", ["KIT_KEY"], {}), ("secrets.get", ["KIT_KEY"], {}), ("secrets.delete", ["KIT_KEY"], {}),
                ("secrets.delete", ["KIT_EXTRA"], {}), tool=True) == [None] * 4
    assert (home / ".env").read_text().split() == ["KIT_NEEDED=v", "OPENAI_API_KEY=keep", "UNDECLARED=keep"]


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
    assert stored["tts"]["rival"] == {"voice": "x"} and stored["web"]["search_backend"] == "exa"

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


@pytest.mark.parametrize(("url", "public"), [
    ("https://h.example:8/v1", "https://h.example:8/v1"), ("https://u:p@h.example/v1?key=k#f", "https://h.example/v1"),
    ("", ""), ("user:pass@h.example/v1", None), ("https://u:p/w@h.example", None), ("https://u:p#w@h.example", None),
    ("http://[bad", None), (3, None),
])
def test_public_url_drops_what_can_hold_a_credential(url: object, public: str | None) -> None:
    assert _public_url(url) == public
