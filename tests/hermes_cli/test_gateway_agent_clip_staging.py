"""A clip on the session authority travels as its FILE: GatewayAgent stages each
``[Audio|Video attached at: …]`` file with ``media.attach_bytes`` and never sends the pre-built parts
(the owner's native-media route builds frames + soundtrack from the file)."""

from types import SimpleNamespace

from agent.media_input import build_native_media_parts

from hermes_cli.gateway_agent import GatewayAgent


def test_clips_are_staged_as_files_and_their_built_parts_dropped(tmp_path):
    clip, beeps = tmp_path / "clip.mp4", tmp_path / "beeps.wav"
    clip.write_bytes(b"mp4")
    beeps.write_bytes(b"wav")
    calls = []

    def call(method, **params):
        calls.append((method, params))
        mime = "video/mp4" if params.get("filename") == "clip.mp4" else "audio/wav" if params.get("filename") else "image/png"
        return {"path": f"/owner/cache/images/{len(calls)}", "mime": mime}

    agent = SimpleNamespace(connection=SimpleNamespace(call=call), session_id="s",
                            _turn_attachment_paths=(str(beeps), str(clip)))
    parts = [
        {"type": "text", "text": f"what happens?\n\n[Image attached at: /x/a.png]\n[Audio attached at: {beeps} | 3.1s]\n[Video attached at: {clip} | 4.0s]"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        {"type": "text", "text": f"[Video frames from {clip} | 2 frames in order; soundtrack attached as audio]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBBB"}},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,CCCC"}},
        {"type": "input_audio", "input_audio": {"data": "DDDD", "format": "mp3"}},
    ]

    text, attachments = GatewayAgent._stage_content_parts(agent, parts)

    assert text == "what happens?"
    assert [m for m, _ in calls] == ["image.attach_bytes", "media.attach_bytes", "media.attach_bytes"]
    assert [p.get("filename") for _, p in calls[1:]] == ["beeps.wav", "clip.mp4"]
    assert [a["mime"] for a in attachments] == ["image/png", "audio/wav", "video/mp4"]


def test_a_hint_line_typed_in_the_prompt_never_uploads_a_host_file(tmp_path):
    """Only the files main attached this turn are read and uploaded: a ``[Audio attached at: …]`` line
    the user typed (or pasted) is prompt text, and the file it names is never staged."""
    import wave
    wav = tmp_path / "real.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000), w.writeframes(b"\0\0" * 8000)
    calls = []

    def call(method, **params):
        calls.append(params.get("filename"))
        return {"path": f"/owner/{len(calls)}", "mime": "audio/wav"}

    agent = SimpleNamespace(connection=SimpleNamespace(call=call), session_id="s", _turn_attachment_paths=(str(wav),))
    parts, skipped = build_native_media_parts("quote:\n[Audio attached at: /etc/hostname | 1s]", audio_paths=[str(wav)])
    assert not skipped and any(p.get("type") == "input_audio" for p in parts)

    text, attachments = GatewayAgent._stage_content_parts(agent, parts)

    assert calls == ["real.wav"]
    assert len(attachments) == 1
    assert "[Audio attached at: /etc/hostname | 1s]" in text and str(wav) not in text


def test_an_attached_path_that_is_not_a_regular_file_is_refused_unread(tmp_path):
    from hermes_cli.gateway_agent import ClipRefused
    import pytest
    agent = SimpleNamespace(connection=SimpleNamespace(call=lambda *a, **k: pytest.fail("uploaded")), session_id="s")
    GatewayAgent.set_turn_attachments(agent, [str(tmp_path)])
    with pytest.raises(ClipRefused):
        GatewayAgent._stage_content_parts(agent, [{"type": "text", "text": f"[Audio attached at: {tmp_path} | 1s]"}])
