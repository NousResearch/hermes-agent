"""Speech from a bot account in a Discord voice channel follows the bot policy its typed messages do.

The voice source is rebuilt from the ``/voice join`` copy (or built fresh for a programmatic join), and
neither carried the speaker's ``Member.bot``. A bot's speech therefore ran as a person's turn: it ignored
``DISCORD_ALLOW_BOTS=none`` and was never counted by the gateway's bot loop guard.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from gateway.config import Platform, PlatformConfig
from gateway.session import SessionSource
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice.grok_voice import DiscordVoiceCallTransport

_GUILD, _TEXT, _JOINER, _BOT, _HUMAN, _UNCACHED = 1, 700, 42, 43, 44, 45


def _runner(
    monkeypatch: pytest.MonkeyPatch, join: str, allow_bots: str | None, inline_mention: bool = True,
    *, include_bot_in_allowlist: bool = True, allow_all_users: bool = False,
):
    for var in ("DISCORD_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_BOTS", "DISCORD_BOTS_REQUIRE_INLINE_MENTION",
                "DISCORD_ALLOWED_USERS"):
        monkeypatch.delenv(var, raising=False)
    allowed = [_JOINER, _HUMAN, _UNCACHED] + ([_BOT] if include_bot_in_allowlist else [])
    if allow_all_users:
        monkeypatch.setenv("DISCORD_ALLOW_ALL_USERS", "true")
    else:
        monkeypatch.setenv("DISCORD_ALLOWED_USERS", ",".join(str(u) for u in allowed))
    if allow_bots is not None:
        monkeypatch.setenv("DISCORD_ALLOW_BOTS", allow_bots)
    if not inline_mention:
        monkeypatch.setenv("DISCORD_BOTS_REQUIRE_INLINE_MENTION", "false")
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._allowed_user_ids = set() if allow_all_users else {str(u) for u in allowed}
    members = {
        _JOINER: SimpleNamespace(id=_JOINER, display_name="joiner", bot=False, roles=[]),
        _BOT: SimpleNamespace(id=_BOT, display_name="relay-bot", bot=True, roles=[]),
        _HUMAN: SimpleNamespace(id=_HUMAN, display_name="person", bot=False, roles=[]),
    }
    guild = SimpleNamespace(id=_GUILD, name="Hermes Server", get_member=members.get)
    adapter._client = SimpleNamespace(get_guild=lambda _id: guild, get_channel=lambda _id: None,
                                      get_user=lambda _id: None)
    adapter._voice_text_channels = {_GUILD: _TEXT}
    joined = SessionSource(platform=Platform.DISCORD, chat_id=str(_TEXT), chat_type="group",
                           user_id=str(_JOINER), user_name="joiner", guild_id=str(_GUILD))
    adapter._voice_sources = {_GUILD: joined.to_dict()} if join == "bound" else {}
    adapter.handle_message = AsyncMock()
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._voice_mode, runner._session_db, runner.session_store = {}, None, MagicMock()
    return runner, adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("join", ["bound", "programmatic"])
@pytest.mark.parametrize("speaker,allow_bots,inline_mention,dispatched,is_bot", [
    (_BOT, None, True, 0, None),          # DISCORD_ALLOW_BOTS defaults to none: a bot's speech is ignored
    (_BOT, "mentions", False, 0, None),   # an utterance cannot @mention Hermes
    (_BOT, "all", True, 0, None),         # by default even "all" needs a typed inline mention
    (_BOT, "all", False, 1, True),        # admitted, and the gateway sees a bot
    (_HUMAN, None, True, 1, False),       # a person is unaffected
    (_UNCACHED, None, True, 1, False),    # a member cache miss still reads as a person
])
async def test_bot_speech_follows_discord_allow_bots(
    monkeypatch: pytest.MonkeyPatch, join: str, speaker: int, allow_bots: str | None,
    inline_mention: bool, dispatched: int, is_bot: bool | None,
) -> None:
    runner, adapter = _runner(monkeypatch, join, allow_bots, inline_mention)

    await runner._handle_voice_channel_input(_GUILD, speaker, "what broke?", adapter=adapter)

    assert adapter.handle_message.await_count == dispatched
    for call in adapter.handle_message.await_args_list:
        source = call.args[0].source
        assert source.user_id == str(speaker)
        assert source.is_bot is is_bot


@pytest.mark.asyncio
async def test_opted_in_bot_omitted_from_human_allowlist_is_admitted_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``DISCORD_ALLOW_BOTS=all`` + ``bots_require_inline_mention=false`` admits a bot at both
    adapter voice intake and the runner even when ``DISCORD_ALLOWED_USERS`` lists only humans."""
    runner, adapter = _runner(
        monkeypatch, "bound", "all", inline_mention=False, include_bot_in_allowlist=False,
    )
    guild = adapter._client.get_guild(_GUILD)
    assert adapter._is_allowed_voice_speaker(_BOT, guild=guild) is True

    await runner._handle_voice_channel_input(_GUILD, _BOT, "status check", adapter=adapter)

    assert adapter.handle_message.await_count == 1
    source = adapter.handle_message.await_args.args[0].source
    assert source.user_id == str(_BOT) and source.is_bot is True


@pytest.mark.asyncio
@pytest.mark.parametrize("join", ["bound", "programmatic"])
async def test_bot_speech_is_refused_while_the_loop_guard_cools_down(
    monkeypatch: pytest.MonkeyPatch, join: str,
) -> None:
    runner, adapter = _runner(monkeypatch, join, "all", inline_mention=False)
    source = runner._voice_input_source(adapter, _GUILD, _BOT, _TEXT)
    guard, conversation = runner._bot_loop_guard_instance(), runner._bot_loop_guard_conversation(source)
    # Spend the conversation's bot budget until it trips.
    assert any(not guard.admit(conversation)[0] for _ in range(1000))

    await runner._handle_voice_channel_input(_GUILD, _BOT, "what broke?", adapter=adapter)
    await runner._handle_voice_channel_input(_GUILD, _HUMAN, "what broke?", adapter=adapter)

    # The bot is held back in the cooling-down chat; a person in the same chat is not.
    assert [call.args[0].source.user_id for call in adapter.handle_message.await_args_list] == [str(_HUMAN)]


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_all_users,include_bot,allow_bots,inline_mention,expected_users", [
    (True, False, None, True, [_HUMAN]),            # allow-all still blocks bots at intake (no STT / timeout reset)
    (False, True, None, True, [_HUMAN]),            # bot on DISCORD_ALLOWED_USERS still blocked under default none
    (False, False, "all", False, [_BOT, _HUMAN]),   # opted-in bot works even when omitted from human allowlist
])
async def test_classic_stt_listen_and_leave_flush_gate_bots_before_stt_and_timeout(
    monkeypatch: pytest.MonkeyPatch, allow_all_users: bool, include_bot: bool,
    allow_bots: str | None, inline_mention: bool, expected_users: list[int],
) -> None:
    _, adapter = _runner(
        monkeypatch, "bound", allow_bots, inline_mention,
        include_bot_in_allowlist=include_bot, allow_all_users=allow_all_users,
    )

    class _OnceReceiver:
        def __init__(self, items: list[tuple[int, bytes]]):
            self._running = True
            self._items = list(items)

        def check_silence(self):
            self._running = False
            return list(self._items)

        def flush_pending(self):
            return list(self._items)

        def stop(self):
            self._running = False

    pcm = b"\x01\x00" * 4800
    # 1. Classic listen loop
    adapter._voice_receivers[_GUILD] = _OnceReceiver([(_BOT, pcm), (_HUMAN, pcm)])
    adapter._reset_voice_timeout = MagicMock()
    adapter._process_voice_input = AsyncMock()
    await adapter._voice_listen_loop(_GUILD)

    assert [call.args[1] for call in adapter._process_voice_input.await_args_list] == expected_users
    assert adapter._reset_voice_timeout.call_count == len(expected_users)

    # 2. Leave flush
    adapter._voice_receivers[_GUILD] = _OnceReceiver([(_BOT, pcm), (_HUMAN, pcm)])
    adapter._process_voice_input = AsyncMock()
    await adapter.leave_voice_channel(_GUILD)

    assert [call.args[1] for call in adapter._process_voice_input.await_args_list] == expected_users


def test_grok_voice_feed_drops_disallowed_bot_and_keeps_human_speaker_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under allow-all with default DISCORD_ALLOW_BOTS=none, Grok Voice drops bot audio so a loud
    ambient/music bot cannot be heard or hijack ``utterance_speaker()`` from a human."""
    _, adapter = _runner(monkeypatch, "bound", None, inline_mention=True, allow_all_users=True)
    transport = DiscordVoiceCallTransport(adapter)
    fed_chunks: list[list[bytes]] = []
    transport._mics[_GUILD] = SimpleNamespace(feed=fed_chunks.append)

    class _Receiver:
        def __init__(self, items):
            self._items = items

        def drain_pending(self):
            items, self._items = self._items, []
            return items

    # Bot-only audio is completely dropped: mic is untouched, last_speaker stays unset.
    transport.feed(_GUILD, _Receiver([(_BOT, b"\x02\x00" * 4000)]))
    assert fed_chunks == []
    assert _GUILD not in transport.last_speaker

    # Shared call: louder bot + quieter human -> only human PCM reaches mic and owns utterance_speaker.
    human_pcm = b"\x01\x00" * 400
    transport.utterance_started(_GUILD)
    transport.feed(_GUILD, _Receiver([(_BOT, b"\x02\x00" * 4000), (_HUMAN, human_pcm)]))
    assert fed_chunks == [[human_pcm]]
    assert transport.last_speaker[_GUILD] == _HUMAN
    assert transport.utterance_speaker(_GUILD) == _HUMAN


def test_grok_voice_feed_admits_opted_in_bot_omitted_from_human_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, adapter = _runner(
        monkeypatch, "bound", "all", inline_mention=False, include_bot_in_allowlist=False,
    )
    transport = DiscordVoiceCallTransport(adapter)
    fed_chunks: list[list[bytes]] = []
    transport._mics[_GUILD] = SimpleNamespace(feed=fed_chunks.append)
    bot_pcm = b"\x03\x00" * 400
    transport.feed(_GUILD, SimpleNamespace(drain_pending=lambda: [(_BOT, bot_pcm)]))

    assert fed_chunks == [[bot_pcm]]
    assert transport.last_speaker[_GUILD] == _BOT


def test_bots_require_inline_mention_refreshes_live_from_config_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Live edits to ``discord.bots_require_inline_mention`` in config.yaml take effect on the next
    voice speaker check without reconnecting."""
    from gateway.platforms._shared import gate_config_version

    for var in ("DISCORD_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_BOTS", "DISCORD_BOTS_REQUIRE_INLINE_MENTION",
                "DISCORD_ALLOWED_USERS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = tmp_path / "config.yaml"
    cfg.write_text("discord:\n  allow_bots: all\n  bots_require_inline_mention: true\n", encoding="utf-8")

    adapter = DiscordAdapter(PlatformConfig(
        enabled=True, token="fake",
        extra={"allow_bots": "all", "bots_require_inline_mention": True},
    ))
    adapter._derive_connect_gates()
    adapter._live_gate_version = gate_config_version(str(tmp_path))
    guild = SimpleNamespace(
        id=_GUILD, name="Hermes Server",
        get_member=lambda uid: SimpleNamespace(id=_BOT, display_name="relay-bot", bot=True, roles=[]) if uid == _BOT else None,
    )
    assert adapter._is_allowed_voice_speaker(_BOT, guild=guild) is False

    # Edit config.yaml to opt into unmentioned bot speech and bump mtime so stat detects the edit.
    cfg.write_text("discord:\n  allow_bots: all\n  bots_require_inline_mention: false\n", encoding="utf-8")
    st = cfg.stat()
    os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    assert adapter._is_allowed_voice_speaker(_BOT, guild=guild) is True


def test_bots_require_inline_mention_isolated_to_owning_profile_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A foreign secret scope (e.g. a satellite profile's .env under multiplex_profiles) must not
    override the owning adapter's snapshotted ``DISCORD_BOTS_REQUIRE_INLINE_MENTION`` policy."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope

    monkeypatch.delenv("DISCORD_BOTS_REQUIRE_INLINE_MENTION", raising=False)
    monkeypatch.delenv("DISCORD_ALLOW_BOTS", raising=False)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake", extra={"allow_bots": "all"}))
    # Snapshot under the owning profile's scope (no override -> default True).
    owner_tok = set_secret_scope({"DISCORD_ALLOW_BOTS": "all"})
    try:
        adapter._snapshot_gate_env()
    finally:
        reset_secret_scope(owner_tok)

    guild = SimpleNamespace(
        id=_GUILD, name="Hermes Server",
        get_member=lambda uid: SimpleNamespace(id=_BOT, display_name="relay-bot", bot=True, roles=[]) if uid == _BOT else None,
    )
    # Even while running inside a satellite scope that sets DISCORD_BOTS_REQUIRE_INLINE_MENTION=false,
    # the owning adapter keeps its own snapshotted policy (True -> bot blocked).
    sat_tok = set_secret_scope({"DISCORD_BOTS_REQUIRE_INLINE_MENTION": "false", "DISCORD_ALLOW_BOTS": "all"})
    try:
        assert adapter._discord_bots_require_inline_mention() is True
        assert adapter._is_allowed_voice_speaker(_BOT, guild=guild) is False
    finally:
        reset_secret_scope(sat_tok)
