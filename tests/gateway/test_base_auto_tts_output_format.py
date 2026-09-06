"""Base-adapter auto-TTS must pass a platform-aware explicit output path.

Regression tests for the cleared-contextvar bug (#57049, #36685): the
post-handler auto-TTS block in ``BasePlatformAdapter._process_message_background``
runs AFTER ``_clear_session_env`` wiped ``HERMES_SESSION_PLATFORM``, so the
TTS tool's contextvar-based ``want_opus`` detection always resolved False on
that path and Opus platforms received MP3 (audio attachment, not a native
voice bubble). The fix passes an explicit output path from
``build_auto_tts_output_path(platform)``, which consults the TTS tool's
``OPUS_VOICE_PLATFORMS`` set — the single source of truth.
"""

import asyncio
import json
import os
import tempfile
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    SendResult,
    build_auto_tts_output_path,
)
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key


class _DummyAdapter(BasePlatformAdapter):
    def __init__(self, platform: Platform):
        super().__init__(PlatformConfig(enabled=True, token="fake-token"), platform)
        self.sent = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append({"chat_id": chat_id, "content": content})
        return SendResult(success=True, message_id="1")

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def stop_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


def _make_voice_event(platform: Platform) -> MessageEvent:
    return MessageEvent(
        text="hello",
        message_type=MessageType.VOICE,
        source=SessionSource(
            platform=platform,
            chat_id="-1001",
            chat_type="group",
        ),
        message_id="voice-1",
    )


def _hold_typing():
    async def hold(*_args, **_kwargs):
        await asyncio.Event().wait()

    return hold


# ---------------------------------------------------------------------------
# build_auto_tts_output_path: OPUS_VOICE_PLATFORMS is the single source of truth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "platform", [Platform.DISCORD, None]
)
def test_output_path_is_mp3_for_non_opus_platforms(platform):
    path = build_auto_tts_output_path(platform)
    assert path.endswith(".mp3"), path


# ---------------------------------------------------------------------------
# Base-adapter auto-TTS block: explicit output_path, no contextvar reliance
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_base_auto_tts_logs_and_skips_playback_when_tool_reports_failure(caplog):
    """A success=False tool result must not deliver a stale/partial file."""
    adapter = _DummyAdapter(Platform.TELEGRAM)
    adapter._keep_typing = _hold_typing()
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter.play_tts = AsyncMock(return_value=SendResult(success=True, message_id="tts-1"))
    adapter.set_message_handler(lambda _event: asyncio.sleep(0, result="reply text"))
    event = _make_voice_event(Platform.TELEGRAM)

    def fake_tts(*, text, output_path=None):
        from pathlib import Path
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"partial")
        return json.dumps({"success": False, "error": "backend exploded"})

    with patch("tools.tts_tool.check_tts_requirements", return_value=True), patch(
        "tools.tts_tool.text_to_speech_tool", side_effect=fake_tts
    ):
        await adapter._process_message_background(
            event, build_session_key(event.source)
        )

    adapter.play_tts.assert_not_awaited()
    assert "[Telegram] Auto-TTS failed: backend exploded" in caplog.text
    # Text reply still goes out.
    assert "reply text" in [sent["content"] for sent in adapter.sent]


@pytest.mark.asyncio
async def test_failed_voice_reply_is_explained_once_per_failure_streak():
    """A rejected TTS key fails every voice reply the same way: the chat is told why ONCE (the text
    reply still goes out each time), and a voice reply that works re-arms the notice."""
    adapter = _DummyAdapter(Platform.TELEGRAM)
    adapter._keep_typing = _hold_typing()
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter.play_tts = AsyncMock(return_value=SendResult(success=True, message_id="tts-1"))
    adapter.set_message_handler(lambda _event: asyncio.sleep(0, result="reply text"))
    event = _make_voice_event(Platform.TELEGRAM)
    outcomes = iter(["401", "401", "ok", "401"])

    def fake_tts(*, text, output_path=None):
        from pathlib import Path
        if next(outcomes) == "ok":
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(b"OggS")
            return json.dumps({"success": True, "file_path": output_path})
        return json.dumps({"success": False, "error": "ElevenLabs TTS error (HTTP 401): Invalid API key"})

    with patch("tools.tts_tool.check_tts_requirements", return_value=True), patch(
        "tools.tts_tool.text_to_speech_tool", side_effect=fake_tts
    ):
        for _ in range(4):
            await adapter._process_message_background(event, build_session_key(event.source))

    notices = [sent["content"] for sent in adapter.sent if sent["content"] != "reply text"]
    assert notices == ["Voice reply failed: ElevenLabs TTS error (HTTP 401): Invalid API key"] * 2
    assert adapter.play_tts.await_count == 1



# ---------------------------------------------------------------------------
# #80386: HERMES_WRITE_SAFE_ROOT must not reject auto-TTS paths (tts_scratch_dir)
# ---------------------------------------------------------------------------


def test_tts_scratch_dir_respects_write_safe_root():
    """Docker defaults HERMES_HOME and WRITE_SAFE_ROOT to the same tree.

    Auto-TTS must land under that tree, not /tmp (which is write-denied).
    """
    from agent.file_safety import is_write_denied
    from gateway.platforms.base import tts_scratch_dir

    base = tempfile.mkdtemp(prefix="tts_scratch_")
    try:
        safe = os.path.join(base, "opt", "data")
        os.makedirs(safe, exist_ok=True)
        os.environ["HERMES_HOME"] = safe
        os.environ["HERMES_WRITE_SAFE_ROOT"] = safe
        os.environ.pop("HERMES_HOME_PROFILE", None)

        scratch = tts_scratch_dir()
        assert scratch.startswith(safe), scratch
        assert not is_write_denied(os.path.join(scratch, "tts_probe")), scratch
        assert os.path.isdir(scratch)
    finally:
        for k in ("HERMES_HOME", "HERMES_WRITE_SAFE_ROOT"):
            os.environ.pop(k, None)
        import shutil

        shutil.rmtree(base, ignore_errors=True)


def test_tts_scratch_dir_falls_back_to_safe_root_when_home_outside():
    """If HERMES_HOME is outside WRITE_SAFE_ROOT, fall back to the safe root."""
    from agent.file_safety import is_write_denied
    from gateway.platforms.base import tts_scratch_dir

    base = tempfile.mkdtemp(prefix="tts_scratch_")
    try:
        home = os.path.join(base, "home")
        safe = os.path.join(base, "safe")
        os.makedirs(home, exist_ok=True)
        os.makedirs(safe, exist_ok=True)
        os.environ["HERMES_HOME"] = home
        os.environ["HERMES_WRITE_SAFE_ROOT"] = safe

        scratch = tts_scratch_dir()
        assert scratch.startswith(safe), scratch
        assert not is_write_denied(os.path.join(scratch, "tts_probe")), scratch
    finally:
        for k in ("HERMES_HOME", "HERMES_WRITE_SAFE_ROOT"):
            os.environ.pop(k, None)
        import shutil

        shutil.rmtree(base, ignore_errors=True)
