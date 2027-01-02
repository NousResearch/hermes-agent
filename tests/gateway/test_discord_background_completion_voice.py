"""Discord voice replies must speak in the live call when the event carries no raw_message.

Field incident (gateway.log, 2026-08-29 01:25-01:28): the operator was in a
live voice call. Voice-origin finals at 01:18 logged
``[Discord] Playing TTS in voice channel``. The 464-char final produced by a
background process completion at 01:28 logged only ``Sending response`` — the
reply arrived as an audio ATTACHMENT in the text channel and nothing played in
the connected voice channel.

Root cause: ``GatewayRunner._send_voice_reply`` resolved the guild through
``_get_guild_id``, which read only ``event.raw_message``. Background-completion
events and voice turns restored by native admission carry no ``raw_message``,
so the guild came back ``None`` and delivery fell through to ``send_voice``.

These tests drive the REAL ``DiscordAdapter`` voice binding state and the REAL
``GatewayRunner`` delivery path. Only the terminal audio egress
(``play_in_voice_channel`` / ``send_voice``) and the TTS synthesiser are
stubbed.
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


GUILD_ID = 900000000000000001
TEXT_CH = "900000000000000002"


# ---------------------------------------------------------------------------
# discord.py mock shim (mirrors tests/gateway/test_discord_document_handling.py)
# ---------------------------------------------------------------------------

def _ensure_discord_mock():
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return
    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.DMChannel = type("DMChannel", (), {})
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.ForumChannel = type("ForumChannel", (), {})
    discord_mod.ui = SimpleNamespace(
        View=object, button=lambda *a, **k: (lambda fn: fn), Button=object
    )
    discord_mod.ButtonStyle = SimpleNamespace(
        success=1, primary=2, secondary=2, danger=3, green=1, grey=2, blurple=2, red=3
    )
    discord_mod.Color = SimpleNamespace(
        orange=lambda: 1, green=lambda: 2, blue=lambda: 3, red=lambda: 4, purple=lambda: 5
    )
    discord_mod.Interaction = object
    discord_mod.Embed = MagicMock
    discord_mod.app_commands = SimpleNamespace(
        describe=lambda **kwargs: (lambda fn: fn),
        choices=lambda **kwargs: (lambda fn: fn),
        Choice=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    ext_mod = MagicMock()
    commands_mod = MagicMock()
    commands_mod.Bot = MagicMock
    ext_mod.commands = commands_mod
    sys.modules.setdefault("discord", discord_mod)
    sys.modules.setdefault("discord.ext", ext_mod)
    sys.modules.setdefault("discord.ext.commands", commands_mod)


_ensure_discord_mock()

from plugins.platforms.discord.adapter import DiscordAdapter


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_adapter():
    """A real DiscordAdapter with real voice-binding state; only the audio egress is stubbed."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=999))
    adapter._voice_text_channels = {GUILD_ID: int(TEXT_CH)}
    adapter._voice_clients = {GUILD_ID: SimpleNamespace(is_connected=lambda: True)}
    adapter.play_in_voice_channel = AsyncMock(return_value=True)
    adapter.send_voice = AsyncMock(return_value=SimpleNamespace(success=True))
    return adapter


def _make_runner(adapter):
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner.config = None
    runner._voice_mode = {runner._voice_key(Platform.DISCORD, TEXT_CH): "all"}
    return runner


def _completion_evt():
    """The queued background-process completion event shape."""
    return {
        "type": "completion",
        "platform": "discord",
        "chat_type": "channel",
        "chat_id": TEXT_CH,
        "user_id": "900000000000000003",
        "session_id": "proc_754b6c5dc9bf",
        "started_at": 1756430743.0,
    }


async def _synthetic_completion_event(runner, adapter):
    """Build the event through the REAL watch-notification injection path.

    This is the seam that produced the field bug: whatever shape
    ``_inject_watch_notification`` hands to ``handle_message`` is exactly what
    the delivery path later has to work with.
    """
    captured = {}

    async def _capture(event):
        captured["event"] = event
        event._gateway_accepted = True  # the admission receipt admit_internal_event requires

    adapter.handle_message = _capture
    accepted = await runner._inject_watch_notification(
        "[IMPORTANT: Background process proc_754b6c5dc9bf completed normally "
        "(exit code 0)]",
        _completion_evt(),
    )
    assert accepted is True, "watch notification was not accepted by the adapter"
    event = captured["event"]
    # Guard the premise of this whole file: the synthetic event genuinely has
    # no raw platform message, so _get_guild_id cannot resolve a guild.
    assert getattr(event, "raw_message", None) is None
    assert GatewayRunner._get_guild_id(event) is None
    assert event.message_type == MessageType.TEXT
    return event


def _fake_tts(monkeypatch):
    def _tool(*, text, output_path, **_kw):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as fh:
            fh.write(b"\x00" * 32)
        return json.dumps({"success": True, "file_path": output_path})

    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", _tool)
    monkeypatch.setattr("speech.synthesis.text_normalize._strip_markdown_for_tts", lambda t: t)


@pytest.fixture(autouse=True)
def _tmp_audio_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))


REPLY = "The background job finished. Two files changed and the tests pass."


# ---------------------------------------------------------------------------
# Background completion and restored voice turn (no raw_message)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_background_completion_final_plays_in_bound_active_voice_session(
    monkeypatch,
):
    """A watch-pattern/background completion final must reach the live mixer.

    Fails before the fix: guild is None, so delivery falls through to
    ``send_voice`` and the operator gets a text-channel audio attachment while
    the voice channel stays silent.
    """
    _fake_tts(monkeypatch)
    adapter = _make_adapter()
    runner = _make_runner(adapter)
    event = await _synthetic_completion_event(runner, adapter)

    assert runner._should_send_voice_reply(event, REPLY, []) is True
    await runner._send_voice_reply(event, REPLY)

    adapter.play_in_voice_channel.assert_awaited_once()
    assert adapter.play_in_voice_channel.await_args.args[0] == GUILD_ID
    # Exactly once, and never ALSO as an attachment.
    adapter.send_voice.assert_not_awaited()



def _restored_voice_turn(chat_id, *, parent_chat_id=None):
    """A voice turn after a real snapshot -> restore_native() round trip (raw_message dropped)."""
    from gateway.session_envelope import restore_native

    source = SessionSource(platform=Platform.DISCORD, chat_id=chat_id, chat_type="group",
                           user_id="900000000000000003", user_name="tester", guild_id=str(GUILD_ID),
                           parent_chat_id=parent_chat_id)
    payload = {"text": "status?", "native_text_v1": {
        "source": {**source.to_dict(), "is_bot": False}, "route": "agent:main:discord:group:" + chat_id,
        "event": {"user_id": source.user_id, "message_id": "m-restored"},
        "timestamp": "2026-12-06T12:00:00", "message_type": MessageType.VOICE.value}}
    event = restore_native(payload)
    assert event.raw_message is None and event.message_type == MessageType.VOICE
    assert event.source.parent_chat_id == parent_chat_id
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_id,parent", [(TEXT_CH, None), ("900000000000000009", TEXT_CH)],
                         ids=["bound-channel", "thread-of-bound-channel"])
async def test_voice_turn_restored_by_native_admission_plays_in_voice_channel(monkeypatch, chat_id, parent):
    """restore_native() drops raw_message; the call bound to this chat (or its parent) still hears it."""
    _fake_tts(monkeypatch)
    adapter = _make_adapter()
    runner = _make_runner(adapter)
    event = _restored_voice_turn(chat_id, parent_chat_id=parent)

    # Every guild consumer sees the call, not only playback: the agent's voice-channel note too.
    adapter.get_voice_channel_context = lambda gid: f"connected in guild {gid}"
    assert runner._voice_channel_sidecar_note(event, event.source, "") == (
        f"[Voice channel now: connected in guild {GUILD_ID}]")
    await runner._send_voice_reply(event, REPLY)

    adapter.play_in_voice_channel.assert_awaited_once()
    assert adapter.play_in_voice_channel.await_args.args[0] == GUILD_ID
    adapter.send_voice.assert_not_awaited()


@pytest.mark.asyncio
async def test_restored_turn_from_another_channel_never_speaks_in_that_guilds_call(monkeypatch):
    """The call is bound to TEXT_CH; a restored turn from channel B of the same guild is not its
    audience. The reply goes to B as an attachment and the agent in B is not told about the call."""
    other = "900000000000000008"
    _fake_tts(monkeypatch)
    adapter = _make_adapter()
    runner = _make_runner(adapter)
    runner._voice_mode[runner._voice_key(Platform.DISCORD, other)] = "all"
    event = _restored_voice_turn(other)

    adapter.get_voice_channel_context = lambda gid: f"connected in guild {gid}"
    assert runner._voice_channel_sidecar_note(event, event.source, "") is None
    await runner._send_voice_reply(event, REPLY)

    adapter.play_in_voice_channel.assert_not_awaited()
    adapter.send_voice.assert_awaited_once()
    assert adapter.send_voice.await_args.kwargs["chat_id"] == other
