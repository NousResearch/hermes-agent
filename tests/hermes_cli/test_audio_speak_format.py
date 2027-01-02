"""POST /api/audio/speak hands a browser without an Ogg decoder something it can play (#181559)."""

import base64
import shutil
import sys

import pytest
from fastapi import HTTPException

from hermes_cli.web_models import TTSSpeakRequest
from hermes_cli.web_routers.audio import speak_text
from speech.audio_container import sniff_container

OGG_STUB = b"OggS" + bytes(24) + b"\x01\x13OpusHead" + bytes(64)


def _stand_in_voice(tmp_path, monkeypatch, output_format, script):
    """A command TTS provider that asks for voice bubbles, as a self-hosted one does."""
    home = tmp_path / ".hermes"
    home.mkdir()
    writer = tmp_path / "voice.py"
    writer.write_text(script, encoding="utf-8")
    (home / "config.yaml").write_text(
        "tts:\n  provider: standin\n  providers:\n    standin:\n      type: command\n"
        f"      command: '\"{sys.executable}\" \"{writer}\" {{output_path}}'\n"
        f"      output_format: {output_format}\n      voice_compatible: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.asyncio
async def test_a_browser_without_ogg_gets_mp3_and_every_other_client_keeps_ogg(tmp_path, monkeypatch):
    _stand_in_voice(tmp_path, monkeypatch, "wav", (
        "import sys, wave\nw = wave.open(sys.argv[1], 'wb')\nw.setparams((1, 2, 24000, 0, 'NONE', ''))\n"
        "w.writeframes(bytes(range(256)) * 90)\nw.close()\n"))

    for body, mime, container in (({"text": "Hello."}, "audio/ogg", "ogg"),
                                  ({"text": "Hello.", "plays_ogg": False}, "audio/mpeg", "mp3")):
        reply = await speak_text(TTSSpeakRequest(**body))
        assert reply["mime_type"] == mime
        assert sniff_container(base64.b64decode(reply["data_url"].split(",", 1)[1])[:12]) == container


@pytest.mark.asyncio
async def test_ogg_that_cannot_be_converted_is_refused_with_the_reason(tmp_path, monkeypatch):
    _stand_in_voice(tmp_path, monkeypatch, "ogg", f"import sys\nopen(sys.argv[1], 'wb').write({OGG_STUB!r})\n")
    monkeypatch.setattr("speech.transcription.audio._find_ffmpeg_binary", lambda: None)

    with pytest.raises(HTTPException) as refused:
        await speak_text(TTSSpeakRequest(text="Hello.", plays_ogg=False))

    assert refused.value.status_code == 422
    assert "ffmpeg" in refused.value.detail
