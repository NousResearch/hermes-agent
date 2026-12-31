"""``sendAudio`` (.mp3/.m4a) gets the same caption formatting as voice notes, plus the track's own
performer/title/cover tags, so Telegram's music player shows a named track instead of raw markdown."""

import shutil
import subprocess
import tempfile
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
import plugins.platforms.telegram.adapter as telegram_adapter
from plugins.platforms.telegram.adapter import TelegramAdapter

_needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed (the CI runner ships without them)",
)


def _cover_bytes(thumbnail) -> bytes:
    """What PTB would upload for ``thumbnail`` (a path or an open handle)."""
    if hasattr(thumbnail, "read"):
        return thumbnail.read()
    with open(thumbnail, "rb") as fh:
        return fh.read()


def _tagged_mp3(tmp_path, size="64x64"):
    cover, mp3 = tmp_path / "cover.png", tmp_path / "song.mp3"
    run = lambda *a: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True,
                                    stdin=subprocess.DEVNULL)
    run("-f", "lavfi", "-i", f"color=c=red:s={size}", "-frames:v", "1", str(cover))
    run("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-i", str(cover), "-map", "0:a", "-map", "1:v",
        "-c:v", "mjpeg", "-disposition:v", "attached_pic", "-metadata", "artist=Hermes Band",
        "-metadata", "title=Probe Song", "-id3v2_version", "3", str(mp3))
    return mp3


@_needs_ffmpeg
@pytest.mark.asyncio
async def test_mp3_send_formats_caption_and_forwards_player_tags(tmp_path):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._bot = MagicMock()
    covers = []
    adapter._bot.send_audio = AsyncMock(
        side_effect=lambda **kw: covers.append(_cover_bytes(kw["thumbnail"])[:2]) or MagicMock(message_id=2))

    result = await adapter.send_voice("123", str(_tagged_mp3(tmp_path)), caption="Here is **your song** (v1.2)!")

    assert result.success is True
    kwargs = adapter._bot.send_audio.await_args.kwargs
    assert kwargs["parse_mode"] == "MarkdownV2"
    assert kwargs["caption"] == "Here is *your song* \\(v1\\.2\\)\\!"
    assert (kwargs["performer"], kwargs["title"]) == ("Hermes Band", "Probe Song")
    assert covers == [b"\xff\xd8"]  # the embedded cover, as a JPEG


@pytest.mark.asyncio
async def test_mp3_caption_entity_rejection_retries_plain(tmp_path):
    """Needs no ffmpeg: an untaggable track still goes out, and the caption retry drops parse_mode."""
    track = tmp_path / "song.mp3"
    track.write_bytes(b"not really an mp3")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._bot = MagicMock()
    adapter._bot.send_audio = AsyncMock(
        side_effect=[Exception("Bad Request: can't parse entities"), MagicMock(message_id=7)])

    result = await adapter.send_voice("123", str(track), caption="*bold* reply")

    assert result.success is True
    retry = adapter._bot.send_audio.await_args_list[1].kwargs
    assert (retry["parse_mode"], retry["caption"]) == (None, "*bold* reply")


@_needs_ffmpeg
@pytest.mark.asyncio
async def test_mp3_caption_retry_still_carries_the_cover(tmp_path):
    """Every attempt (caption fallback included) uploads the full cover, not a drained handle."""
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._bot = MagicMock()
    covers = []

    def _send(**kw):
        covers.append(_cover_bytes(kw["thumbnail"]))
        if len(covers) == 1:
            raise Exception("Bad Request: can't parse entities")
        return MagicMock(message_id=8)

    adapter._bot.send_audio = AsyncMock(side_effect=_send)

    result = await adapter.send_voice("123", str(_tagged_mp3(tmp_path)), caption="*bold* reply")

    assert result.success is True
    assert len(covers) == 2 and covers[0][:2] == b"\xff\xd8" and covers[1] == covers[0]


@_needs_ffmpeg
@pytest.mark.asyncio
async def test_mp3_still_sends_when_the_cover_cannot_be_written(tmp_path, monkeypatch):
    """A full or unwritable temp dir costs the cover art, never the track itself."""
    mp3 = _tagged_mp3(tmp_path)

    def _no_space(*_a, **_kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tempfile, "mkstemp", _no_space)
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._bot = MagicMock()
    adapter._bot.send_audio = AsyncMock(return_value=MagicMock(message_id=9))

    result = await adapter.send_voice("123", str(mp3), caption="track")

    assert result.success is True
    kwargs = adapter._bot.send_audio.await_args.kwargs
    assert "thumbnail" not in kwargs and kwargs["title"] == "Probe Song"


@_needs_ffmpeg
@pytest.mark.asyncio
async def test_mp3_tall_cover_thumbnail_fits_telegram_320_box(tmp_path):
    """Telegram caps a thumbnail at 320px on BOTH sides; portrait art must shrink to fit, not to 320 wide."""
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._bot = MagicMock()
    dims = []

    def _send(**kw):
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                                kw["thumbnail"]], capture_output=True, text=True, check=True)
        dims.append(tuple(int(n) for n in probe.stdout.strip().split(",")))
        return MagicMock(message_id=10)

    adapter._bot.send_audio = AsyncMock(side_effect=_send)

    result = await adapter.send_voice("123", str(_tagged_mp3(tmp_path, "64x640")), caption="track")

    assert result.success is True
    (width, height), = dims
    assert width <= 320 and height <= 320 and height > width


@pytest.mark.asyncio
async def test_mp3_player_fields_reach_send_audio_and_the_cover_is_removed(tmp_path, monkeypatch):
    """Runs without ffmpeg (as on CI): whatever the tag reader found reaches sendAudio, then the cover is deleted."""
    track, cover = tmp_path / "song.mp3", tmp_path / "cover.jpg"
    track.write_bytes(b"not really an mp3")
    cover.write_bytes(b"\xff\xd8 cover")
    monkeypatch.setattr(telegram_adapter, "audio_player_fields", lambda _path: {
        "performer": "Hermes Band", "title": "Probe Song", "thumbnail_path": str(cover)})
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._bot = MagicMock()
    adapter._bot.send_audio = AsyncMock(return_value=MagicMock(message_id=12))

    result = await adapter.send_voice("123", str(track), caption="track")

    assert result.success is True
    kwargs = adapter._bot.send_audio.await_args.kwargs
    assert (kwargs["performer"], kwargs["title"], kwargs["thumbnail"]) == ("Hermes Band", "Probe Song", str(cover))
    assert not cover.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("codec, sent_as", [(b"OpusHead", "send_voice"), (b"\x01vorbis", "send_document")])
async def test_only_real_opus_is_sent_as_a_voice_note(tmp_path, monkeypatch, codec, sent_as):
    """An ``.ogg`` can hold Vorbis, which a voice bubble cannot play: unconverted, it goes out as the file it is."""
    monkeypatch.setattr("gateway.platforms.base.transcode_to_ogg_opus", lambda *a, **kw: None)
    ogg = tmp_path / "reply.ogg"
    ogg.write_bytes(b"OggS" + bytes(22) + b"\x01\x1e" + codec + bytes(40))
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._bot = MagicMock()
    for method in ("send_voice", "send_document"):
        setattr(adapter._bot, method, AsyncMock(return_value=MagicMock(message_id=2)))

    assert (await adapter.send_voice("123", str(ogg), is_voice=True)).success
    assert [m for m in ("send_voice", "send_document") if getattr(adapter._bot, m).await_count] == [sent_as]
