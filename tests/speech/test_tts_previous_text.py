"""The text spoken before a sentence reaches ElevenLabs as context and nobody as speech."""

from types import SimpleNamespace

import pytest

from hermes_cli.plugin_media import PluginMedia
from speech.synthesis import streaming
from tools import tts_tool


@pytest.fixture
def requests_sent(tmp_path, monkeypatch):
    """A profile on ElevenLabs whose vendor SDK records each request."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    sent = []

    def convert(*, streaming=False, **request):
        assert streaming == (request.get("output_format") == "pcm_24000")
        sent.append(request)
        return iter([b"ID3 audio"])

    client = SimpleNamespace(text_to_speech=SimpleNamespace(
        convert=convert, convert_as_stream=lambda **kw: convert(streaming=True, **kw),
    ))
    monkeypatch.setattr(tts_tool, "_import_elevenlabs", lambda: lambda **_kw: client)
    monkeypatch.setattr(tts_tool, "_resolve_provider_key", lambda *_args: "key")
    return home, sent


@pytest.mark.parametrize(("model", "context"), [
    ("eleven_multilingual_v2", "Is it raining?"), ("eleven_v4", "Is it raining?"),
    ("eleven_v3", None), ("eleven_v3_conversational", None),
])
def test_elevenlabs_gets_the_context_unless_the_model_refuses_it(requests_sent, model, context):
    home, sent = requests_sent
    (home / "config.yaml").write_text(
        f"tts:\n  provider: elevenlabs\n  elevenlabs: {{model_id: {model}, streaming_model_id: {model}}}\n", encoding="utf-8")
    media = PluginMedia(home)
    media.synthesize("Yes, it is.", previous_text="**Is it raining?**")
    assert media.stream_pcm("Yes, it is.", lambda _chunk, _rate: True, previous_text="**Is it raining?**")
    assert [request["text"] for request in sent] == ["Yes, it is."] * 2
    assert [request.get("previous_text") for request in sent] == [context] * 2

    sent.clear()
    media.synthesize("Yes, it is.")
    assert media.stream_pcm("Yes, it is.", lambda _chunk, _rate: True)
    assert not any("previous_text" in request for request in sent)


def test_a_long_reply_gets_the_context_on_its_first_request_only(requests_sent):
    home, sent = requests_sent
    (home / "config.yaml").write_text(
        "tts:\n  provider: elevenlabs\n  elevenlabs: {max_text_length: 30}\n", encoding="utf-8")
    PluginMedia(home).synthesize("The first sentence is here. The second one follows it.", previous_text="Before.")
    assert len(sent) > 1
    assert [request.get("previous_text") for request in sent] == ["Before."] + [None] * (len(sent) - 1)


def test_other_streamers_ignore_it(requests_sent, monkeypatch):
    home, _sent = requests_sent
    spoken = []

    class Plain(streaming.StreamingTTSProvider):
        @staticmethod
        def available():
            return True

        def stream(self, text):
            spoken.append(text)
            yield b"ab"

    monkeypatch.setitem(streaming._REGISTRY, "plain", Plain)
    (home / "config.yaml").write_text("tts: {provider: plain}\n", encoding="utf-8")
    assert PluginMedia(home).stream_pcm("Now this.", lambda _chunk, _rate: True, previous_text="Before.")
    assert spoken == ["Now this."]
