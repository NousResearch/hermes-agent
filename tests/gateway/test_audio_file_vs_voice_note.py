"""An attached audio FILE arrives as MessageType.AUDIO (file attachment, native audio or a path note);
a recorded voice message stays VOICE (speech-to-text), and so does audio the platform does not label."""

from unittest.mock import AsyncMock, patch

import pytest

from gateway.platforms.event import MessageType
from tests.gateway.test_signal import _make_dm_envelope, _make_signal_adapter, _stub_rpc
from tests.gateway.test_whatsapp_cloud import _make_adapter as _make_wa_cloud_adapter


def test_slack_audio_type_follows_the_voice_clip_marker():
    from plugins.platforms.slack.adapter import SlackAdapter

    assert SlackAdapter._media_message_type(["audio/mpeg"], voice_clip=False) == MessageType.AUDIO
    assert SlackAdapter._media_message_type(["audio/mp4"], voice_clip=True) == MessageType.VOICE


@pytest.mark.asyncio
@pytest.mark.parametrize("flag,expected", [(False, MessageType.AUDIO), (True, MessageType.VOICE), (None, MessageType.VOICE)])
async def test_signal_audio_file_vs_voice_note(monkeypatch, flag, expected):
    att = {"contentType": "audio/mpeg", "id": "a1", "size": 1024, "filename": "song.mp3"}
    if flag is not None:
        att["isVoiceNote"] = flag
    adapter = _make_signal_adapter(monkeypatch)
    adapter._rpc, _ = _stub_rpc(None)
    seen = []
    adapter.handle_message = AsyncMock(side_effect=seen.append)
    adapter._fetch_attachment = AsyncMock(return_value=("/tmp/song.mp3", ".mp3"))
    await adapter._handle_envelope(_make_dm_envelope("+15559876543", [att]))
    assert seen and seen[0].message_type == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("note_state", ["missing", "oversize", "cached"])
async def test_signal_routes_only_cached_audio(monkeypatch, note_state):
    from gateway.run_inbound import GatewayInboundMixin

    note = {"id": "note", "contentType": "audio/ogg", "isVoiceNote": True}
    if note_state == "oversize":
        note["size"] = 1024**3
    upload = {"id": "upload", "contentType": "audio/ogg", "isVoiceNote": False}
    adapter = _make_signal_adapter(monkeypatch)
    adapter.handle_message = AsyncMock()
    files = {"note": None if note_state == "missing" else "note.ogg", "upload": "upload.ogg"}
    adapter._fetch_attachment = AsyncMock(side_effect=lambda key: (files[key], ".ogg"))

    await adapter._handle_envelope(_make_dm_envelope("+15559876543", [note, upload]))

    event = adapter.handle_message.await_args.args[0]
    _, speech, audio_files, _ = GatewayInboundMixin._classify_inbound_media(event, False)
    if note_state == "cached":
        # Signal classifies a mixed message with a recorded note as voice.
        assert event.message_type == MessageType.VOICE
        assert speech == ["note.ogg", "upload.ogg"] and not audio_files
    else:
        assert event.message_type == MessageType.AUDIO
        assert audio_files == ["upload.ogg"] and not speech


@pytest.mark.asyncio
@pytest.mark.parametrize(("mime", "flag", "expected"), [
    ("application/octet-stream", True, MessageType.VOICE),
    ("application/octet-stream", False, MessageType.AUDIO),
    (None, False, MessageType.AUDIO),
])
async def test_signal_audio_identified_from_cached_bytes(monkeypatch, mime, flag, expected):
    import base64

    att = {"id": "clip", "contentType": mime, "isVoiceNote": flag}
    adapter = _make_signal_adapter(monkeypatch)
    adapter._rpc, _ = _stub_rpc({"data": base64.b64encode(b"OggS" + bytes(64)).decode()})
    adapter.handle_message = AsyncMock()

    await adapter._handle_envelope(_make_dm_envelope("+15559876543", [att]))

    event = adapter.handle_message.await_args.args[0]
    assert event.message_type == expected
    assert event.media_types == ["audio/ogg"]


@pytest.mark.asyncio
@pytest.mark.parametrize("voice,expected", [(False, MessageType.AUDIO), (True, MessageType.VOICE), (None, MessageType.VOICE)])
async def test_whatsapp_cloud_audio_file_vs_voice_message(voice, expected):
    adapter = _make_wa_cloud_adapter()
    audio = {"id": "media1", "mime_type": "audio/mpeg"}
    if voice is not None:
        audio["voice"] = voice
    raw = {"from": "1555", "id": "wamid.a1", "timestamp": "0", "type": "audio", "audio": audio}
    with patch.object(adapter, "_should_process_message", return_value=True), patch.object(
            adapter, "_collect_inbound_media", AsyncMock(return_value=(["/tmp/a.mp3"], ["audio/mpeg"], ""))):
        event = await adapter._build_message_event_from_cloud(raw, {"1555": "U"}, {})
    assert event is not None and event.message_type == expected
