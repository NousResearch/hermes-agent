"""Classic CLI attachment routing: every attachment kind reaches the model (hermes_cli/cli_chat_turn_mixin.py)."""

import wave
from pathlib import Path

from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin


class _CLI(CLIChatTurnMixin):
    model, provider, requested_provider, agent = "gpt-6.3-astra", "openai-codex", "openai-codex", None

    def _preprocess_images_with_vision(self, text, images, *, announce=True):
        return "\n".join(f"[The user attached an image. Here's what it contains:\nA red square ({Path(p).name})]"
                         for p in images) + f"\n\n{text}"


def test_text_mode_image_beside_native_audio_is_described_not_dropped(tmp_path, monkeypatch):
    image, audio = tmp_path / "photo.jpg", tmp_path / "note.wav"
    image.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16_000), w.writeframes(b"\0\0" * 16_000)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"agent": {"image_input_mode": "text", "audio_input_mode": "native"}})

    parts = _CLI()._chat_route_images("compare these", [image, audio])

    assert [p["type"] for p in parts] == ["text", "input_audio"]
    assert "A red square (photo.jpg)" in parts[0]["text"] and "compare these" in parts[0]["text"]
    assert f"[Audio attached at: {audio} |" in parts[0]["text"]
