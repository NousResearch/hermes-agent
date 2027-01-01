"""Discord mode selection at the real join boundary; external I/O is stubbed."""
import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from plugins.platforms.discord import adapter as discord_adapter
from plugins.platforms.discord.voice.receiver import VoiceReceiver
from tests.waiting import async_wait_until


@pytest.fixture
def joining_adapter(monkeypatch):
    monkeypatch.setattr("speech.transcription.transcriber._HAS_OPENAI", True)
    monkeypatch.setattr("speech.transcription.transcriber._resolve_openai_audio_client_config",
                        lambda: ("synthetic", "https://audio.invalid/v1"))
    adapter = object.__new__(discord_adapter.DiscordAdapter)
    adapter._client = MagicMock()
    adapter._voice_locks = {}
    adapter._voice_clients = {}
    adapter._voice_receivers = {}
    adapter._voice_listen_tasks = {}
    adapter._voice_text_channels = {}
    adapter._voice_sources = {}
    adapter._voice_timeout_tasks = {}
    adapter._voice_fx_cfg = {}
    adapter._allowed_user_ids = {"42"}
    adapter._reset_voice_timeout = MagicMock()
    adapter._voice_listen_loop = AsyncMock()
    channel = SimpleNamespace(id=70, guild=SimpleNamespace(id=7), connect=AsyncMock())
    channel.connect.return_value = SimpleNamespace(channel=channel, is_connected=lambda: True)
    monkeypatch.setattr(discord_adapter, "DISCORD_AVAILABLE", True)
    monkeypatch.setattr(discord_adapter, "VoiceReceiver", MagicMock())
    return adapter, channel


@pytest.mark.asyncio
async def test_fresh_join_latches_mode_and_repeated_join_keeps_it(joining_adapter, monkeypatch):
    adapter, channel = joining_adapter
    config = {"discord": {"voice_stt": {"mode": "openai_contextual"}}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    try:
        assert await adapter.join_voice_channel(channel)
        assert getattr(adapter, "_voice_stt_modes", {}).get(7) == "openai_contextual"
        receiver = adapter._voice_receivers[7]
        assert receiver.require_explicit_mapping is True
        config["discord"]["voice_stt"]["mode"] = "configured"
        assert await adapter.join_voice_channel(channel)
        assert adapter._voice_stt_modes[7] == "openai_contextual"
        assert adapter._voice_receivers[7] is receiver
        channel.connect.assert_awaited_once()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,explicit_mapping", [
    ("configured", False),
    ("openai_contextual", True),
    ("openai_live_high", True),
])
async def test_connected_channel_move_restores_latched_mapping_policy(
    joining_adapter, monkeypatch, mode, explicit_mapping,
):
    adapter, channel = joining_adapter
    existing = channel.connect.return_value
    existing.user = SimpleNamespace(id=999)
    existing.move_to = AsyncMock(side_effect=lambda target: setattr(existing, "channel", target))
    adapter._voice_clients[7] = existing
    adapter._voice_stt_modes = {7: mode}
    receiver = VoiceReceiver(existing, allowed_user_ids={"42"})
    receiver._running = True
    receiver.require_explicit_mapping = explicit_mapping
    receiver.MIN_SPEECH_DURATION = 0
    adapter._voice_receivers[7] = receiver
    receiver.map_ssrc(100, 42)
    receiver._decoders[100] = object()
    receiver._buffer_decoded_pcm(100, b"old channel audio")
    settings = MagicMock(return_value=(
        "openai_contextual" if mode == "configured" else "configured", {},
    ))
    monkeypatch.setattr(discord_adapter, "_read_discord_stt_settings", settings)
    target = SimpleNamespace(id=71, guild=channel.guild, members=[SimpleNamespace(id=42)], voice_states={42: None})

    assert await adapter.join_voice_channel(target)

    existing.move_to.assert_awaited_once_with(target)
    settings.assert_not_called()
    assert adapter._voice_stt_modes[7] == mode
    assert receiver._ssrc_to_user == {}
    assert receiver._ssrc_generation == {}
    assert receiver._decoders == {}
    assert receiver._buffers == {}
    assert receiver._last_packet_time == {}
    assert receiver.drain_stream_chunks() == []
    assert receiver._channel_move_pending is False
    assert receiver.require_explicit_mapping is explicit_mapping

    # Without a new SPEAKING event, only configured mode may infer the sole member.
    receiver._buffer_decoded_pcm(101, b"new channel audio")
    assert receiver.flush_pending() == ([] if explicit_mapping else [(42, b"new channel audio")])
    # An arrival-time guess must never become an explicit Discord mapping.
    assert receiver._ssrc_to_user == {}
    assert receiver.drain_stream_chunks() == []


@pytest.mark.asyncio
async def test_cancel_during_live_teardown_restores_old_channel_capture(joining_adapter):
    adapter, channel = joining_adapter
    existing = channel.connect.return_value
    existing.move_to = AsyncMock()
    adapter._voice_clients[7] = existing
    adapter._voice_stt_modes = {7: "openai_live_high"}
    receiver = VoiceReceiver(existing)
    receiver._running = receiver.require_explicit_mapping = True
    receiver.map_ssrc(100, 42)
    receiver._buffer_decoded_pcm(100, b"old audio")
    adapter._voice_receivers[7] = receiver

    async def abort_pending():
        move.cancel()

    adapter._voice_live_transcribers = {7: SimpleNamespace(abort_pending=abort_pending)}
    target = SimpleNamespace(id=71, guild=channel.guild)
    move = asyncio.create_task(adapter.join_voice_channel(target))
    with pytest.raises(asyncio.CancelledError):
        await move
    existing.move_to.assert_not_awaited()
    receiver._buffer_decoded_pcm(100, b"fresh audio")
    assert [chunk[3:] for chunk in receiver.drain_stream_chunks()] == [(42, b"fresh audio")]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["openai_contextual", "openai_live_high"])
async def test_explicit_mode_refuses_disabled_stt_before_join(joining_adapter, monkeypatch, mode):
    adapter, channel = joining_adapter
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "stt": {"enabled": False}, "discord": {"voice_stt": {"mode": mode}},
    })
    try:
        with pytest.raises(ValueError, match="stt.enabled"):
            await adapter.join_voice_channel(channel)
        channel.connect.assert_not_awaited()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
async def test_contextual_join_reports_unavailable_audio_before_connect(joining_adapter, monkeypatch):
    adapter, channel = joining_adapter
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "discord": {"voice_stt": {"mode": "openai_contextual"}},
    })
    resolver = MagicMock(side_effect=ValueError("sensitive diagnostic"))
    monkeypatch.setattr("speech.transcription.transcriber._resolve_openai_audio_client_config", resolver)
    try:
        with pytest.raises(ValueError, match="OpenAI audio") as failure:
            await adapter.join_voice_channel(channel)
        assert "sensitive diagnostic" not in str(failure.value)
        channel.connect.assert_not_awaited()
        assert 7 not in getattr(adapter, "_voice_stt_modes", {})
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("launch_url,named_env,yaml_url,error", [
    pytest.param("https://launch.invalid/v1", "OPENAI_API_KEY=named", None, None,
                 id="launch-endpoint-does-not-block-named-default"),
    pytest.param("https://api.openai.com/v1",
                 "STT_OPENAI_BASE_URL=https://named.invalid/v1\nVOICE_TOOLS_OPENAI_KEY=named",
                 None, "endpoint", id="named-foreign-endpoint-refused"),
    pytest.param("https://api.openai.com:443/v1",
                 "STT_OPENAI_BASE_URL=https://api.openai.com:443/v1\nVOICE_TOOLS_OPENAI_KEY=named",
                 None, None, id="explicit-default-https-port"),
    pytest.param("https://api.openai.com/v1", "", None, "direct OpenAI API key",
                 id="missing-named-key-never-borrows-launch-keys"),
    pytest.param("https://launch.invalid/v1", "STT_OPENAI_BASE_URL=https://named.invalid/v1\nOPENAI_API_KEY=named",
                 "https://api.openai.com/v1", None, id="named-yaml-endpoint-wins"),
])
async def test_live_join_uses_joining_profile_endpoint_and_key(
    joining_adapter, monkeypatch, tmp_path, launch_url, named_env, yaml_url, error,
):
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context
    from gateway.run import _profile_runtime_scope
    from hermes_cli.config import load_env

    adapter, channel = joining_adapter
    launch = tmp_path / "launch"
    named = launch / "profiles" / "named"
    named.mkdir(parents=True)
    (launch / ".env").write_text(
        f"STT_OPENAI_BASE_URL={launch_url}\nVOICE_TOOLS_OPENAI_KEY=launch-voice\nOPENAI_API_KEY=launch-general\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(launch))
    for key, value in load_env().items():  # Mirror the launch profile's published environment.
        monkeypatch.setenv(key, value)
    (named / ".env").write_text(named_env, encoding="utf-8")
    config = "discord:\n  voice_stt:\n    mode: openai_live_high\n"
    if yaml_url:
        config += f"stt:\n  openai:\n    base_url: {yaml_url}\n"
    (named / "config.yaml").write_text(config, encoding="utf-8")

    token = set_multiplex_context(True)
    try:
        with _profile_runtime_scope(named, hydrate_secrets=False):
            if error:
                with pytest.raises(ValueError, match=error):
                    await adapter.join_voice_channel(channel)
                channel.connect.assert_not_awaited()
                assert not adapter._voice_live_transcribers
            else:
                assert await adapter.join_voice_channel(channel)
                assert adapter._voice_live_transcribers[7]._api_key == "named"
    finally:
        reset_multiplex_context(token)
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
async def test_foreign_live_base_url_refused_before_any_key_read(joining_adapter, monkeypatch):
    adapter, channel = joining_adapter
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "stt": {"openai": {"base_url": "https://foreign.invalid/v1", "api_key": "synthetic"}},
        "discord": {"voice_stt": {"mode": "openai_live_high"}},
    })
    keys = MagicMock(side_effect=AssertionError("credential read before endpoint validation"))
    monkeypatch.setattr("hermes_cli.config.get_env_value", keys)
    try:
        with pytest.raises(ValueError, match="endpoint"):
            await adapter.join_voice_channel(channel)
        keys.assert_not_called()
        channel.connect.assert_not_awaited()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["configured", "openai_contextual"])
async def test_only_configured_join_starts_native_grok_voice(joining_adapter, monkeypatch, mode):
    adapter, channel = joining_adapter
    calls = adapter._voice_live_calls = MagicMock()
    adapter._voice_mixers = {7: object()}
    adapter._install_voice_mixer = AsyncMock()
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"discord": {"voice_stt": {"mode": mode}}})
    try:
        assert await adapter.join_voice_channel(channel)
        if mode == "configured":
            adapter._install_voice_mixer.assert_awaited_once_with(7, channel.connect.return_value)
            calls.start.assert_called_once_with(7, calls.load_config.return_value)
        else:
            calls.start.assert_not_called()
            calls.load_config.assert_not_called()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
async def test_failed_live_receiver_releases_join_and_controller(joining_adapter, monkeypatch):
    adapter, channel = joining_adapter
    config = {"discord": {"voice_stt": {"mode": "openai_live_high"}}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    live = "plugins.platforms.discord.live_transcription"
    monkeypatch.setattr(f"{live}.resolve_openai_realtime_api_key", lambda cfg: "synthetic")
    controller = SimpleNamespace(close=AsyncMock())
    monkeypatch.setattr(f"{live}.DiscordLiveTranscriptionController", lambda **kwargs: controller)
    channel.connect.return_value.disconnect = AsyncMock()
    receiver = MagicMock()
    monkeypatch.setattr(discord_adapter, "VoiceReceiver", MagicMock(return_value=receiver))
    receiver.start.side_effect = RuntimeError("no capture")
    with pytest.raises(RuntimeError, match="no capture"):
        await adapter.join_voice_channel(channel, text_channel_id=11)
    controller.close.assert_awaited_once_with()
    receiver.stop.assert_called_once_with()
    channel.connect.return_value.disconnect.assert_awaited_once_with(force=True)
    assert not adapter._voice_stt_modes and not adapter._voice_live_transcribers
    assert not adapter._voice_clients and not adapter._voice_text_channels and not adapter._voice_listen_tasks


@pytest.mark.asyncio
async def test_cancelled_conversion_cannot_recreate_or_dispatch_audio(monkeypatch):
    adapter = object.__new__(discord_adapter.DiscordAdapter)
    adapter._voice_input_callback = AsyncMock()
    entered = asyncio.Event()
    release = threading.Event()
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    files = []

    def convert(_pcm, path):
        files.append(Path(path))
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        files[0].write_bytes(b"wav")
        loop.call_soon_threadsafe(finished.set)

    transcribe = MagicMock()
    monkeypatch.setattr(VoiceReceiver, "pcm_to_wav", staticmethod(convert))
    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio", transcribe)
    task = asyncio.create_task(adapter._process_voice_input(7, 42, b"pcm", None))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 2)
    try:
        await async_wait_until(lambda: not files[0].exists(), timeout=2, what="cancelled WAV cleanup")
    finally:
        files[0].unlink(missing_ok=True)
    transcribe.assert_not_called()
    adapter._voice_input_callback.assert_not_awaited()


def test_grok_drain_releases_capacity_for_new_speakers():
    receiver = VoiceReceiver(MagicMock())
    receiver._running = True
    for ssrc in range(1, receiver.MAX_ACTIVE_SSRC_BUFFERS + 2):
        receiver.map_ssrc(ssrc, 42)
        receiver._buffer_decoded_pcm(ssrc, b"sample")
        assert receiver.drain_pending() == [(42, b"sample")]
    assert receiver.drain_stream_chunks() == []


@pytest.mark.asyncio
async def test_unreadable_stt_config_does_not_select_another_route(joining_adapter, monkeypatch, caplog):
    adapter, channel = joining_adapter
    monkeypatch.setattr("hermes_cli.config.load_config", MagicMock(side_effect=RuntimeError("fixture-private-detail")))
    try:
        with pytest.raises(ValueError, match="configuration unavailable"):
            await adapter.join_voice_channel(channel)
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())
    channel.connect.assert_not_awaited()
    assert "fixture-private-detail" not in caplog.text
