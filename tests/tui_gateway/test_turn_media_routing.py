"""Queued audio/video reach the model natively (or as path notes) and display as labels."""

from types import SimpleNamespace

from tui_gateway import server


def _route(monkeypatch, tmp_path, mode):
    clip = tmp_path / "beeps.wav"
    clip.write_bytes(b"RIFF" + b"\0" * 2048)
    monkeypatch.setattr("agent.media_input.decide_media_input_mode", lambda kind, *a, **k: mode)
    monkeypatch.setattr("agent.image_routing.decide_image_input_mode", lambda *a, **k: "native")
    monkeypatch.setattr("agent.media_input._probe", lambda p: SimpleNamespace(duration=1.5, has_video=False, has_audio=True))
    agent = SimpleNamespace(provider="nous", model="openai/gpt-6.3-astra", api_mode="chat_completions")
    return clip, server._route_turn_attachments(agent, "how many beeps?", [str(clip)])


def test_native_audio_becomes_an_input_audio_part_with_its_hint(monkeypatch, tmp_path):
    clip, message = _route(monkeypatch, tmp_path, "native")

    assert message[0] == {"type": "text", "text": f"how many beeps?\n\n[Audio attached at: {clip} | 1.5s]"}
    assert message[1]["type"] == "input_audio" and message[1]["input_audio"]["format"] == "wav"


def test_text_mode_audio_is_a_path_note(monkeypatch, tmp_path):
    clip, message = _route(monkeypatch, tmp_path, "text")

    assert message == f"[The user attached an audio file at: {clip}]\n\nhow many beeps?"


def test_transcript_shows_media_labels_not_hints_or_group_labels():
    content = [
        {"type": "text", "text": "what happens?\n\n[Audio attached at: /m/beeps.wav | 1.5s]\n[Video attached at: /m/clip.mp4 | 4.0s]"},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        {"type": "text", "text": "[Video frames from /m/clip.mp4 | 8 frames in order; soundtrack attached as audio]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
    ]

    assert server._user_media_display_text(content) == "what happens?\n\n[audio: beeps.wav]\n[video: clip.mp4]"
    assert server._user_media_display_text("[The user attached a video at: /m/clip.mp4]\n\nWhat's in this attachment?") == "[video: clip.mp4]"
