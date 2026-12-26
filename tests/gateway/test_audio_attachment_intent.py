"""Audio file intent survives pending-event merges, queueing and native admission recovery.

Platform adapters record per-attachment voice intent in ``MessageEvent.media_is_voice``; the Weixin
adapter's side of the contract is covered by the weixin plugin in NousResearch/hermes-official-plugins.
"""

from pathlib import Path

import pytest

from gateway.platforms.base import merge_pending_message_event
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner


@pytest.mark.parametrize(("flags", "voice", "files"), [
    ([True], ["/cache/voice.silk"], []),
    ([False], [], ["/cache/voice.silk"]),
])
def test_per_attachment_flag_decides_stt_over_message_type(flags, voice, files):
    event = MessageEvent(text="", message_type=MessageType.VOICE, media_urls=["/cache/voice.silk"],
                         media_types=["audio/silk"], media_is_voice=flags)
    _, got_voice, got_files, _ = GatewayRunner._classify_inbound_media(event, False)
    assert got_voice == voice
    assert got_files == files


def test_mixed_voice_and_audio_file_in_one_event_route_separately():
    event = MessageEvent(text="", message_type=MessageType.VOICE,
                         media_urls=["/cache/song.m4a", "/cache/voice.silk", "/cache/image.jpg"],
                         media_types=["audio/mp4", "audio/silk", "image/jpeg"],
                         media_is_voice=[False, True, False])
    images, voice, files, _ = GatewayRunner._classify_inbound_media(event, False)
    assert images == ["/cache/image.jpg"]
    assert voice == ["/cache/voice.silk"]
    assert files == ["/cache/song.m4a"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("with_mime", [False, True])
def test_pending_merge_preserves_voice_and_audio_file_intent(reverse, with_mime):
    events = [MessageEvent(text="", message_type=MessageType.AUDIO,
                           media_urls=["/cache/song.mp3"], media_types=["audio/mpeg"]),
              MessageEvent(text="", message_type=MessageType.VOICE,
                           media_urls=["/cache/voice.ogg"], media_types=["audio/ogg"])]
    if not with_mime:
        for event in events:
            event.media_types = []
    if reverse:
        events.reverse()
    pending = {"session": events[0]}
    merge_pending_message_event(pending, "session", events[1])
    _, voice, files, _ = GatewayRunner._classify_inbound_media(pending["session"], False)
    assert voice == ["/cache/voice.ogg"]
    assert files == ["/cache/song.mp3"]


@pytest.mark.asyncio
async def test_native_envelope_preserves_mixed_audio_intent(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.session_authority import initialize_session_authority
    from gateway.session_envelope import restore_native, snapshot_native
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    from persistence_assembly import close_stores_under

    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "15551234567")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"session_path": str(tmp_path / "wa")}))
    runner.adapters = {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="audio")
    paths = [tmp_path / "song.mp3", tmp_path / "voice.ogg"]
    for path in paths:
        path.write_bytes(b"audio fixture " + path.name.encode())
    chat = "15551234567@s.whatsapp.net"
    event = MessageEvent(text="compare", source=adapter.build_source(chat_id=chat, user_id=chat),
                         message_type=MessageType.VOICE, media_urls=list(map(str, paths)),
                         media_types=["audio/mpeg", "audio/ogg"], media_is_voice=[False, True])
    try:
        restored = restore_native(snapshot_native(runner, event))
        assert restored.media_is_voice == [False, True]
        _, voice, files, _ = runner._classify_inbound_media(restored, False)
        assert len(voice) == len(files) == 1
        assert Path(voice[0]).read_bytes() == paths[1].read_bytes()
        assert Path(files[0]).read_bytes() == paths[0].read_bytes()
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
