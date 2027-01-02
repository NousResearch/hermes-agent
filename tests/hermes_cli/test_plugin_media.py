"""A plugin consuming host-selected media routes under both isolation settings."""

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import get_secret
from agent.transcription_provider import TranscriptionProvider
from agent.tts_provider import TTSProvider
from hermes_cli import plugins
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.tools.test_vision_native_fast_path import _TINY_PNG
from tools.registry import registry


class Reader(TranscriptionProvider):
    name = "studio-reader"

    def transcribe(self, file_path: str, **options: object) -> dict[str, object]:
        assert Path(file_path).read_bytes() == b"recording"
        assert get_secret("STUDIO_VARIANT") == "selected"
        return {"success": True, "transcript": options["language"], "provider": self.name}


class HearingReader(Reader):
    def transcribe(self, file_path: str, **options: object) -> dict[str, object]:
        return {**super().transcribe(file_path, **options), "language": "fra", "language_probability": 0.93}


class Speaker(TTSProvider):
    name = "studio-speaker"
    streams_pcm = True
    stream_sample_rate = 16000

    def synthesize(self, text: str, output_path: str, **options: object) -> str:
        Path(output_path).write_bytes(f"{options['voice']}:{text}".encode())
        return output_path

    def stream(self, text: str, **options: object) -> Iterator[bytes]:
        assert options["format"] == "pcm" and options["voice"] == "Reed"
        yield b"ab"
        yield b"cd"


_CONSUMER = """
import json
import os
from dataclasses import asdict


def register(ctx):
    def speak(args, **kwargs):
        selected = ctx.media.settings()
        assert isinstance(selected.wake_surfaces, tuple)
        transcript = ctx.media.transcribe(args["path"])
        clip = ctx.media.synthesize(transcript.text, previous_text="never spoken")
        assert isinstance(clip.paths, tuple)
        chunks = []

        def take(chunk, rate):
            chunks.append((chunk.decode(), rate))
            return False

        async def delayed(chunk, rate):
            return True

        try:
            ctx.media.stream_pcm(transcript.text, delayed)
        except TypeError:
            pass
        else:
            raise AssertionError("async callback accepted")
        assert ctx.media.stream_pcm(transcript.text, take, previous_text="never spoken")
        return json.dumps([os.getpid(), asdict(selected), asdict(transcript), asdict(clip), chunks])

    ctx.register_tool(name="speak_clip", toolset="studio", schema={"parameters": {"type": "object"}}, handler=speak)
"""


@pytest.mark.parametrize(("mode", "reports"), [("in_process", False), ("host", True)])
def test_speech_uses_the_calling_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, reports: bool,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"studio": _CONSUMER}, isolation=mode)
    with (home / "config.yaml").open("a", encoding="utf-8") as file:
        file.write("stt: {provider: studio-reader, language: fr}\ntts: {provider: studio-speaker, voice: Reed}\n"
                   "wake_word: {enabled: true, surface: tui, provider: openwakeword, phrase: studio}\n")
    path = tmp_path / "input.mp3"
    path.write_bytes(b"recording")
    manager = plugins.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        owner = plugins.PluginContext(plugins.PluginManifest(name="offline"), manager)
        owner.register_transcription_provider(HearingReader() if reports else Reader())
        owner.register_tts_provider(Speaker())
        with bind_state(scope_for_profile(home), secrets={"STUDIO_VARIANT": "selected"}, terminal=False):
            result = registry.dispatch("speak_clip", {"path": str(path)}, scope=manager.scope_key)
        assert isinstance(result, str)
        report = json.loads(result)
        assert isinstance(report, list), report
        pid, selected, transcript, clip, chunks = report
        assert (pid != os.getpid()) == (mode == "host")
        assert selected == {"transcription_enabled": True, "transcription_provider": "studio-reader", "language": "fr",
                            "synthesis_provider": "studio-speaker", "voice": "Reed", "wake_phrase": "studio",
                            "wake_surfaces": ["tui"]}
        assert transcript == {"text": "fr", "provider": "studio-reader",
                              "language": "fr" if reports else None, "language_probability": 0.93 if reports else None}
        audio = Path(clip["paths"][0])
        assert audio.is_relative_to(home) and audio.read_bytes() == b"Reed:fr"
        assert clip["provider"] == "studio-speaker" and chunks == [["ab", 16000]]
        from agent.secret_scope import reset_secret_scope, set_secret_scope

        other = tmp_path / "other"
        marker = set_secret_scope({}, profile_home=str(other))
        try:
            with pytest.raises(PermissionError):
                owner.media.settings()
        finally:
            reset_secret_scope(marker)
        with bind_state(scope_for_profile(other), secrets={}, terminal=False):
            with pytest.raises(PermissionError):
                owner.media.settings()
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


def test_local_recognition_never_switches_to_the_configured_cloud_or_ignores_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from speech.transcription import transcriber

    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    config = home / "config.yaml"
    config.write_text("stt: {enabled: true, provider: elsewhere}\n", encoding="utf-8")
    media = plugins.PluginContext(plugins.PluginManifest(name="offline"), plugins.get_plugin_manager()).media
    with pytest.raises(ValueError, match="Audio file not found"):
        media.transcribe(str(tmp_path / "missing.wav"))
    with pytest.raises(ValueError, match="Text is required"):
        media.synthesize("")
    recording = tmp_path / "voice.mp3"
    recording.write_bytes(b"voice")
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_transcribe_local", lambda path, model: {
        "provider": "local", "success": True, "transcript": Path(path).read_bytes().decode(),
    })
    assert media.transcribe_local(str(recording)).text == "voice"
    monkeypatch.setattr(transcriber, "_transcribe_local", lambda path, model: {
        "success": False, "error": "Recognizer unavailable at https://example.invalid?token=not-for-display",
    })
    with pytest.raises(ValueError, match="Recognizer unavailable") as failure:
        media.transcribe_local(str(recording))
    assert "not-for-display" not in str(failure.value)
    config.write_text("stt: {enabled: false}\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="disabled"):
        media.transcribe_local(str(recording))


@pytest.mark.parametrize(("provider", "key", "voice"), [("edge", "voice", "en-GB-SoniaNeural"), ("xai", "voice_id", "eve2")])
def test_selected_voice_does_not_inherit_plugin_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, key: str, voice: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    (home / "config.yaml").write_text(
        f"tts:\n  provider: {provider}\n  voice: stale\n  {provider}:\n    {key}: {voice}\nstt: {{enabled: false}}\n",
        encoding="utf-8",
    )
    media = plugins.PluginContext(plugins.PluginManifest(name="speaker"), plugins.get_plugin_manager()).media
    assert media.settings().voice == voice


def test_cached_media_obeys_the_host_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.auxiliary_client import clear_runtime_main, set_runtime_main

    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    media = plugins.PluginContext(plugins.PluginManifest(name="studio"), plugins.get_plugin_manager()).media
    calls = []

    def fetch(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/movie":
            return httpx.Response(200, headers={"Content-Type": "video/mp4"}, content=b"clip")
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=_TINY_PNG)

    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_client",
                        lambda **kw: httpx.Client(transport=httpx.MockTransport(fetch), **kw))
    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda url: url.startswith("https://assets.invalid/"))
    with pytest.raises(ValueError):
        media.cache("image", "https://refused.invalid/picture")
    image = Path(media.cache("image", "https://assets.invalid/picture"))
    video = Path(media.cache("video", "https://assets.invalid/movie"))
    assert calls == ["/picture", "/movie"]
    assert image.is_relative_to(home / "cache/generated/images") and image.read_bytes() == _TINY_PNG
    assert video.is_relative_to(home / "cache/generated/videos") and video.read_bytes() == b"clip"
    set_runtime_main("openrouter", "anthropic/claude-opus-4.6")
    try:
        monkeypatch.setattr("agent.image_routing.decide_image_input_mode", lambda *args: "native")
        with pytest.raises(ValueError, match="image_url is required"):
            asyncio.run(media.native_image("", "Which color?"))
        inline = asyncio.run(media.native_image(str(image), "Which color?"))
        assert inline.data_url.startswith("data:image/png;base64,") and "Which color?" in inline.text
        monkeypatch.setattr("agent.image_routing.decide_image_input_mode", lambda *args: "text")
        with pytest.raises(PermissionError):
            asyncio.run(media.native_image(str(image), "Which color?"))
    finally:
        clear_runtime_main()
