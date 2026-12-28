"""A chat that takes no voice messages (a Telegram privacy setting) still gets the audio, as an ordinary file."""

from types import SimpleNamespace

import pytest
from telegram.error import BadRequest

from gateway.config import PlatformConfig
from gateway.platforms import base
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.standalone import _telegram_send_one_media


class _Chat:
    """A bot whose chat refuses voice notes, or anything else with ``error``."""

    def __init__(self, error="Voice_messages_forbidden"):
        self.error, self.got, self.notices = error, [], []

    async def send_voice(self, **kwargs):
        raise BadRequest(self.error)

    async def send_audio(self, *, audio, caption=None, **kwargs):
        self.got.append(("audio", audio.read(), caption))
        return SimpleNamespace(message_id=7)

    async def send_document(self, *, chat_id, document, caption=None, filename=None, message_thread_id=None, **kwargs):
        assert "duration" not in kwargs  # sendDocument has no such field
        self.got.append(("document", document.read(), caption))
        return SimpleNamespace(message_id=7)

    async def send_message(self, *, text, **kwargs):
        self.notices.append(text)
        return SimpleNamespace(message_id=8)


@pytest.fixture
def transcoder(monkeypatch, tmp_path):
    def to_ogg(path):
        ogg = tmp_path / "transcoded.ogg"
        ogg.write_bytes(b"OggS")
        return str(ogg)
    monkeypatch.setattr(base, "transcode_to_ogg_opus", to_ogg)


@pytest.mark.asyncio
@pytest.mark.parametrize("name, kind", [("reply.ogg", "document"), ("reply.wav", "document"), ("reply.mp3", "audio")])
async def test_refused_voice_note_arrives_as_a_file(tmp_path, transcoder, name, kind):
    clip = tmp_path / name
    clip.write_bytes(b"the original")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="1:x"))
    adapter._bot = chat = _Chat()

    result = await adapter.send_voice("5", str(clip), caption="**Good** morning", is_voice=True)

    assert result.success and result.message_id == "7"
    # Formatted either way, and no "couldn't deliver" notice beside the file.
    assert chat.got == [(kind, b"the original", "*Good* morning" if kind == "audio" else None)]
    assert chat.notices == ([] if kind == "audio" else ["*Good* morning"])


@pytest.mark.asyncio
async def test_other_voice_refusal_keeps_the_notice(tmp_path):
    clip = tmp_path / "reply.ogg"
    clip.write_bytes(b"the original")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="1:x"))
    adapter._bot = chat = _Chat("Wrong file identifier")

    await adapter.send_voice("5", str(clip), is_voice=True)

    assert chat.got == [] and len(chat.notices) == 1


@pytest.mark.asyncio
async def test_standalone_send_falls_back_too(tmp_path):
    clip = tmp_path / "reply.ogg"
    clip.write_bytes(b"the original")
    chat = _Chat()

    await _telegram_send_one_media(chat, 5, str(clip), True, caption=None, parse_mode=None, has_html=False,
                                   thread_kwargs={}, force_document=False)

    assert chat.got == [("document", b"the original", None)]
