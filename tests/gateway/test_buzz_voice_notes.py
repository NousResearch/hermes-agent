"""Buzz voice notes arrive as dummy-video MP4s and must dispatch as VOICE for STT."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageType
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

_buzz_mod = load_plugin_adapter("buzz")
_voice_notes = _buzz_mod._voice_notes
BuzzAdapter = _buzz_mod.BuzzAdapter

SELF_PUBKEY = "9fd5c7ba6d3ef224da78f541e0fcb9c50f72cc63edb19aae76ac6a0474dfa860"
SELF_NPUB = "npub1nl2u0wnd8mezfknc74q7pl9ec58h9nrrakce4tnk434qgaxl4psqe5twr6"
OTHER_PUBKEY = "a" * 64
CHANNEL = "ccc2bc1a-7a82-5a8f-8c4e-57a070cbe7cd"

_ENV_VARS = (
    "BUZZ_RELAY_URL",
    "BUZZ_PRIVATE_KEY",
    "BUZZ_CHANNELS",
    "BUZZ_HOME_CHANNEL",
    "BUZZ_ALLOWED_USERS",
    "BUZZ_REACTION_ONLY_USERS",
    "BUZZ_ALLOW_ALL_USERS",
    "BUZZ_POLL_INTERVAL",
    "BUZZ_AUTH_TAG",
    "BUZZ_CLI_PATH",
    "BUZZ_CREDENTIALS_FILE",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_buzz_mod, "_DEFAULT_CREDENTIALS_DIR", tmp_path / "no-creds")
    yield


def _make_adapter():
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(enabled=True, extra={"relay_url": "https://test.relay"})
    adapter = BuzzAdapter(cfg)
    adapter._self_pubkey = SELF_PUBKEY
    adapter._self_npub = SELF_NPUB
    adapter._display_name = "Chip"
    adapter._private_key = "nsec1test"
    adapter.set_authorization_check(lambda *_args: True)
    return adapter


def _capture_dispatch(adapter):
    captured = []

    async def capture(event):
        captured.append(event)

    async def cli(args, *, input_text=None):
        assert args[:2] == ["media", "get"]
        output_path = args[args.index("-o") + 1]
        Path(output_path).write_bytes(b"fake-buzz-media")
        return 0, "", ""

    adapter.handle_message = capture
    adapter._message_handler = AsyncMock()
    adapter.send_reaction = AsyncMock(return_value=True)
    adapter._run_cli = cli
    adapter.set_authorization_check(lambda *_args: True)
    return captured


class TestBuzzVoiceNoteClassification:
    def test_reclassify_rewrites_voice_note_to_audio(self, monkeypatch, tmp_path):
        path = tmp_path / "voice-note.mp4"
        path.write_bytes(b"fake-buzz-voice-note")
        monkeypatch.setattr(_voice_notes, "probe_mp4_voice_note_layout", lambda _path: True)
        cached = CachedMedia(str(path), "video/mp4", "video", "voice-note-1.mp4")
        rewritten = _voice_notes.reclassify_buzz_voice_note(cached, "voice-note-1.mp4", "")
        assert rewritten.kind == "audio"
        assert rewritten.media_type == "audio/mp4"
        assert _voice_notes.is_buzz_voice_note(rewritten)

    def test_dummy_video_layout_is_enough_without_a_voice_note_name(self, monkeypatch, tmp_path):
        path = tmp_path / "buzz_deadbeef.mp4"
        path.write_bytes(b"fake-buzz-voice-note")
        monkeypatch.setattr(_voice_notes, "probe_mp4_voice_note_layout", lambda _path: True)
        cached = CachedMedia(str(path), "video/mp4", "video", "buzz_deadbeef.mp4")
        rewritten = _voice_notes.reclassify_buzz_voice_note(cached, "buzz_deadbeef.mp4", "")
        assert rewritten.kind == "audio"
        assert rewritten.media_type == "audio/mp4"
        assert _voice_notes.is_buzz_voice_note(rewritten)

    def test_reclassify_leaves_real_video_alone(self, monkeypatch, tmp_path):
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"fake-real-video")
        monkeypatch.setattr(_voice_notes, "probe_mp4_voice_note_layout", lambda _path: False)
        cached = CachedMedia(str(path), "video/mp4", "video", "clip.mp4")
        rewritten = _voice_notes.reclassify_buzz_voice_note(cached, "clip.mp4", "")
        assert rewritten.kind == "video"
        assert rewritten.media_type == "video/mp4"
        assert not _voice_notes.is_buzz_voice_note(rewritten)

    def test_voice_note_name_is_enough_when_probe_is_unavailable(self, monkeypatch, tmp_path):
        path = tmp_path / "voice-note.mp4"
        path.write_bytes(b"fake-buzz-voice-note")
        monkeypatch.setattr(_voice_notes, "probe_mp4_voice_note_layout", lambda _path: None)
        cached = CachedMedia(str(path), "video/mp4", "video", "buzz_deadbeef.mp4")
        rewritten = _voice_notes.reclassify_buzz_voice_note(
            cached, "voice-note-1797849045133.mp4", "![voice-note-1797849045133.mp4]()"
        )
        assert rewritten.kind == "audio"
        assert rewritten.media_type == "audio/mp4"
        assert _voice_notes.is_buzz_voice_note(rewritten)


class TestBuzzVoiceNoteDispatch:
    @pytest.mark.asyncio
    async def test_reclassified_voice_note_sets_voice_message_type(self):
        adapter = _make_adapter()
        adapter._user_names[OTHER_PUBKEY] = "Other"
        adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
        cached = _voice_notes.BuzzCachedMedia(
            "/cache/voice-note.mp4", "audio/mp4", "audio", "voice-note-1.mp4", voice_note=True,
        )
        adapter._cache_inbound_attachments = AsyncMock(return_value=[cached])
        dispatched = []

        async def capture(**kwargs):
            dispatched.append(kwargs)

        adapter._dispatch_message = capture
        event = {
            "id": "voice-note-imeta",
            "pubkey": OTHER_PUBKEY,
            "content": "@Chip inspect",
            "created_at": 1000,
            "kind": 9,
            "tags": [
                ["h", CHANNEL],
                [
                    "imeta",
                    "url https://test.relay/media/voice",
                    "m video/mp4",
                    "x " + "a" * 64,
                    "size 1",
                    "filename voice-note-1.mp4",
                ],
            ],
        }

        await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)

        assert dispatched[-1]["message_type"] is MessageType.VOICE
        assert dispatched[-1]["media_types"] == ["audio/mp4"]

    @pytest.mark.asyncio
    async def test_buzz_voice_note_mp4_is_dispatched_as_voice(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
        monkeypatch.setattr(_voice_notes, "probe_mp4_voice_note_layout", lambda path: True)
        adapter = _make_adapter()
        captured = _capture_dispatch(adapter)
        media_url = f"https://test.relay/media/{'9' * 64}.mp4"

        await adapter._dispatch_message(
            text=f"![voice-note-1797849045133.mp4]({media_url})",
            chat_id=CHANNEL,
            chat_type="dm",
            user_id=OTHER_PUBKEY,
            user_name="Joel",
            message_id="voice-note-media-event",
            created_at=1008,
        )

        event = captured[0]
        assert event.message_type == MessageType.VOICE
        assert event.media_types == ["audio/mp4"]
        assert len(event.media_urls) == 1

    @pytest.mark.asyncio
    async def test_real_mp4_video_stays_video(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
        monkeypatch.setattr(_voice_notes, "probe_mp4_voice_note_layout", lambda path: False)
        adapter = _make_adapter()
        captured = _capture_dispatch(adapter)
        media_url = f"https://test.relay/media/{'8' * 64}.mp4"

        await adapter._dispatch_message(
            text=f"![clip.mp4]({media_url})",
            chat_id=CHANNEL,
            chat_type="dm",
            user_id=OTHER_PUBKEY,
            user_name="Joel",
            message_id="real-video-media-event",
            created_at=1009,
        )

        event = captured[0]
        assert event.message_type == MessageType.VIDEO
        assert event.media_types == ["video/mp4"]
        assert len(event.media_urls) == 1
