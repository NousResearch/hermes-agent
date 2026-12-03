"""``GatewayVoiceRealtimeMixin`` on a real ``GatewayRunner``.

``GatewayRunner.__init__`` never sets ``_voice_realtime_controllers``; every path that writes it
creates it on first use.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from speech.voice.realtime.config import load_realtime_config


@pytest.fixture
def runner(tmp_path):
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    runner._VOICE_MODE_PATH = tmp_path / "gateway_voice_mode.json"
    runner._gateway_loop = MagicMock()  # the TurnRunner only schedules onto it when a consult runs
    return runner


def _adapter(session):
    return SimpleNamespace(_owner_profile=None, voice_realtime_session=lambda guild_id: session)


def test_first_controller_build_creates_the_map(runner, monkeypatch):
    monkeypatch.setattr("gateway.voice_realtime.mixin.read_raw_config", dict)
    assert "_voice_realtime_controllers" not in vars(runner)
    session = SimpleNamespace(alive=True)
    adapter = _adapter(session)

    controller = runner._ensure_voice_realtime_controller(5, adapter=adapter)

    assert controller is not None and controller.session is session
    assert runner._voice_realtime_controller(adapter, 5) is controller


def test_narration_follows_the_sessions_own_config(runner, monkeypatch):
    """The session carries its profile's ``voice.realtime``; the gateway's (here: narration off)
    is only the fallback for a session without one."""
    monkeypatch.setattr("gateway.voice_realtime.mixin.read_raw_config", dict)
    session = SimpleNamespace(alive=True, _cfg=load_realtime_config({"realtime": {"narrate_progress": True}}))

    controller = runner._ensure_voice_realtime_controller(5, adapter=_adapter(session))

    assert controller._narrate is True


@pytest.mark.asyncio
async def test_leave_on_a_runner_without_controllers(runner):
    adapter = MagicMock()
    adapter.platform = Platform.DISCORD
    adapter._owner_profile = None
    adapter.is_in_voice_channel.return_value = True
    adapter.leave_voice_channel = AsyncMock()
    runner.adapters = {Platform.DISCORD: adapter}
    source = SessionSource(platform=Platform.DISCORD, chat_id="123", chat_type="channel")
    event = MessageEvent(text="/voice leave", message_type=MessageType.TEXT, source=source)
    event.raw_message = SimpleNamespace(guild_id=111, guild=None)

    assert await runner._handle_voice_channel_leave(event) == t("gateway.voice.channel_left")

    adapter.leave_voice_channel.assert_awaited_once_with(111)
    assert runner._voice_realtime_controller(adapter, 111) is None
