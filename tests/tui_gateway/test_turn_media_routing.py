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


def test_transcript_keeps_clip_paths_not_group_labels_or_notes():
    """The projection keeps one path-bearing hint per clip (Desktop plays it after a reload; the TUI
    labels it ``[audio: name]`` with ui-tui/src/lib/imageNotes.ts), never the group label or payload."""
    content = [
        {"type": "text", "text": "what happens?\n\n[Audio attached at: /m/beeps.wav | 1.5s]\n[Video attached at: /m/clip.mp4 | 4.0s]"},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        {"type": "text", "text": "[Video frames from /m/clip.mp4 | 8 frames in order; soundtrack attached as audio]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
    ]

    assert server._user_media_display_text(content) == (
        "what happens?\n\n[Audio attached at: /m/beeps.wav | 1.5s]\n[Video attached at: /m/clip.mp4 | 4.0s]")
    assert server._user_media_display_text(
        "[The user attached a video at: /m/clip.mp4]\n\nWhat's in this attachment?") == "[Video attached at: /m/clip.mp4]"


def test_gateway_text_mode_note_projects_as_the_clip_hint():
    """A text-mode turn on the session owner carries the inbound path note; the transcript shows the
    clip, not the note prose."""
    note = ("[The user sent a video attachment: 'clip.mp4'. It is saved at: /h/native-inputs/ab/clip.mp4. "
            "Its content is not inlined here. If the user's request involves what the video contains, inspect "
            "or process it yourself — for example by passing the path to a video analysis or media tool — "
            "instead of asking the user to describe it. Only ask what to do with it if their intent is genuinely unclear.]")

    assert server._user_media_display_text(f"{note}\n\nwhich words?") == (
        "which words?\n\n[Video attached at: /h/native-inputs/ab/clip.mp4]")
