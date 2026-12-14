"""A clip on the session authority travels as its FILE: GatewayAgent stages each
``[Audio|Video attached at: …]`` file with ``media.attach_bytes`` and never sends the pre-built parts
(the owner's native-media route builds frames + soundtrack from the file)."""

from types import SimpleNamespace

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

    agent = SimpleNamespace(connection=SimpleNamespace(call=call), session_id="s")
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
