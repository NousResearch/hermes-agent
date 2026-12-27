"""Profile storage, settings ownership and cached media through the two SDK loaders."""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

import providers
from agent.delegation_context import delegated_child_context
from agent.runtime_scope import bind_profile_scope, bind_state, scope_for_profile
from agent.transcription_provider import TranscriptionProvider
from agent.tts_provider import TTSProvider
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from hermes_cli import plugins
from hermes_cli.plugins_state import PluginState
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call
from tools.registry import registry


_MEDIA = """
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.providers import ImageGenProvider

class Painter(ImageGenProvider):
    name = "paint"
    def generate(self, prompt, **kwargs):
        return {"success": True}

plugin = Plugin()
plugin.provider(Painter())

@plugin.tool
def paint_status(ctx: ToolCall, name: str, key: str):
    services = ctx.services
    setting = services.settings.provider("image_gen", name, key)
    path = services.media.cache("image", "https://images.example.invalid/result")
    return [setting, path, (services.data_dir / "ledger").read_text()]
"""

_MODEL = """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()

def build(services):
    class Local(ProviderProfile):
        def build_extra_body(self, **kwargs):
            try:
                services.secrets.get("UNDECLARED_FLAG")
            except ValueError:
                pass
            else:
                raise AssertionError("undeclared name accepted")
            return {"pid": os.getpid(), "folder": str(services.data_dir), "version": services.version,
                    "matches": services.secrets.get("LISTING_VARIANT") == kwargs.get("variant")}
    return Local(name="listing")

plugin.model_provider(build)
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_provider_reads_only_its_settings_and_caches_with_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"paint-plugin": _MEDIA}, isolation=mode)
    data = home / "plugin-data" / "paint-plugin"
    data.mkdir(parents=True)
    (data / "ledger").write_text("kept")
    with (home / "config.yaml").open("a") as config:
        config.write("image_gen:\n  paint:\n    model: canvas\n  other:\n    model: unrelated\n")
    calls: list[str] = []

    def receive(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "image/jpeg"}, content=b"picture")

    def check(url: str) -> bool:
        calls.append(url)
        return True

    monkeypatch.setattr("utils.url_safety.is_safe_url", check)
    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_client",
                        lambda **kw: httpx.Client(transport=httpx.MockTransport(receive), **kw))
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        result = json.loads(handle_function_call("paint_status", {"name": "paint", "key": "model"}))
        assert isinstance(result, list), result
        model, image, ledger = result
        assert (model, ledger) == ("canvas", "kept")
        assert Path(image).parent == home / "cache" / "generated" / "images"
        assert Path(image).suffix == ".jpg" and Path(image).read_bytes() == b"picture"
        for name, key in (("other", "model"), ("paint", "api_key")):
            assert "error" in json.loads(handle_function_call("paint_status", {"name": name, "key": key}))
        assert calls == ["https://images.example.invalid/result"]
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


_RUN = """
import asyncio
import gc
import os
import weakref
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.services import CronExecution, PluginInventory, SpeechSettings

plugin = Plugin()

@plugin.tool
def run_status(ctx: ToolCall, path: str):
    media = ctx.services.media
    chunks = []

    def take(chunk, rate):
        chunks.append([chunk.decode(), rate])
        return False

    async def later(chunk, rate):
        return True

    try:
        media.stream_pcm("hello", later)
    except TypeError:
        pass
    else:
        raise AssertionError("async receiver accepted")
    try:
        asyncio.run(media.native_image(path, "Describe"))
    except PermissionError:
        pass
    else:
        raise AssertionError("text-only route accepted an image")
    selected = media.settings()
    assert isinstance(selected, SpeechSettings)
    listing = ctx.services.inventory()
    assert isinstance(listing, PluginInventory)
    tool = next(item for item in listing.tools if item.name == "run_status")
    run = ctx.session.cron
    assert run is None or isinstance(run, CronExecution)
    receiver = weakref.ref(take)
    streamed = media.stream_pcm("hello", take)
    del take
    gc.collect()
    assert receiver() is None, "stream receiver retained after delivery"
    return dict(
        pid=os.getpid(), streamed=streamed, chunks=chunks,
        voice=[selected.synthesis_provider, selected.voice], heard=media.transcribe(path).text,
        local=media.transcribe_local(path).provider, spoken=open(media.synthesize("hi").paths[0]).read(), images=media.accepts_images(),
        enabled=next(item for item in listing.plugins if item.key == "reporter").enabled,
        tool=[tool.name, tool.toolset], execution=run.execution_id if run else None,
    )
"""


class _Speaker(TTSProvider):
    name = "run-speaker"
    streams_pcm = True
    stream_sample_rate = 16000

    def synthesize(self, text: str, output_path: str, **options: object) -> str:
        Path(output_path).write_text(f"{options['voice']}:{text}")
        return output_path

    def stream(self, text: str, **options: object) -> Iterator[bytes]:
        yield f"{options['voice']}:{text}".encode()
        yield b"unwanted"


class _Listener(TranscriptionProvider):
    name = "run-listener"

    def transcribe(self, file_path: str, **options: object) -> dict[str, object]:
        return {"success": True, "transcript": Path(file_path).read_text(), "provider": self.name}


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_tool_uses_speech_lists_the_profile_and_sees_its_cron_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from speech.transcription import transcriber

    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_transcribe_local", lambda path, model: {
        "success": True, "transcript": Path(path).read_text(), "provider": "offline",
    })
    monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: False)
    home = _home_with_plugins(tmp_path, monkeypatch, {"reporter": _RUN}, isolation=mode)
    with (home / "config.yaml").open("a") as config:
        config.write("tts: {provider: run-speaker, voice: Reed}\nstt: {provider: run-listener}\n")
    recording = tmp_path / "note.mp3"
    recording.write_text("call me back")
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)

    def report() -> dict[str, object]:
        result = registry.dispatch("run_status", {"path": str(recording)}, scope=manager.scope_key)
        assert isinstance(result, str)
        reply = json.loads(result)
        assert isinstance(reply, dict) and "error" not in reply, reply
        return reply

    try:
        assert not manager.failed_loads()
        owner = plugins.PluginContext(plugins.PluginManifest(name="voice"), manager)
        owner.register_tts_provider(_Speaker())
        owner.register_transcription_provider(_Listener())
        first = report()
        assert (first.pop("pid") != os.getpid()) == (mode == "host")
        assert first == {
            "streamed": True, "chunks": [["Reed:hello", 16000]], "voice": ["run-speaker", "Reed"],
            "heard": "call me back", "local": "offline", "spoken": "Reed:hi", "images": False, "enabled": True,
            "tool": ["run_status", "reporter"], "execution": None,
        }
        token = enter_cron_execution({"id": "nightly"}, "run-7", {"source": "builtin"})
        try:
            assert report()["execution"] == "run-7"
            with delegated_child_context("child"):
                assert report()["execution"] is None
        finally:
            exit_cron_execution(token)
        assert report()["execution"] is None
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_model_storage_uses_the_package_id_in_the_serving_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from hermes_cli.version_info import _reset_version_info_cache

    _reset_version_info_cache()
    home = _home_with_plugins(tmp_path, monkeypatch, {"sample-model": _MODEL}, isolation=mode)
    (home / "plugins" / "sample-model" / "plugin.yaml").write_text(
        "name: sample-model\nkind: model-provider\nrequires_env: [LISTING_VARIANT]\n"
    )
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            profile = providers.get_provider_profile("listing")
            assert profile is not None, providers.plugin_load_errors()
            for variant in ("short", "long"):
                with bind_state(scope_for_profile(home), secrets={"LISTING_VARIANT": variant}, terminal=False):
                    reply = profile.build_extra_body(variant=variant)
                    assert reply and reply["matches"]
            assert reply and (reply["pid"] != os.getpid()) == (mode == "host")
            from hermes_cli.version_info import get_version_info

            assert reply["version"] == get_version_info().base_version
            assert Path(reply["folder"]) == home / "plugin-data" / "sample-model"
            if mode == "in_process":
                sibling = tmp_path / "sibling"
                sibling.mkdir()
                with bind_profile_scope(sibling, hydrate_secrets=False):
                    other = profile.build_extra_body()
                    assert other and Path(other["folder"]) == sibling / "plugin-data" / "sample-model"
        finally:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_legacy_settings_allow_defaults_unless_a_mapping(tmp_path, monkeypatch, mode):
    source = """
from hermes_sdk import Plugin, ToolCall
plugin = Plugin()

@plugin.tool
def report_enabled(ctx: ToolCall):
    return {"enabled": ctx.services.settings.get("enabled", True)}
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"reporter": source}, isolation=mode)
    config = home / "config.yaml"
    base = config.read_text()
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        def report():
            return json.loads(handle_function_call("report_enabled", {}))

        assert report() == {"enabled": True}
        for value in ("null", "false", "[]", "text", "3"):
            config.write_text(base + f"  reporter: {value}\n")
            assert report() == {"enabled": True}, value
        config.write_text(base + "  reporter: {enabled: false}\n")
        assert report() == {"enabled": False}
        config.write_text(base + "  reporter: null\n  entries: {reporter: {settings: {enabled: false}}}\n")
        assert report() == {"enabled": False}
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def test_existing_hashed_state_survives_an_upgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_cli.plugins_manifest import _portable_data_namespace

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old = tmp_path / "plugin-data" / _portable_data_namespace("sample-ledger")
    old.mkdir(parents=True)
    (old / "state.json").write_text('{"marker": "saved"}')
    assert PluginState("sample-ledger").get("marker") == "saved"
