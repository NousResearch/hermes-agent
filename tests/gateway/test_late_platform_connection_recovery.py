"""A bot that was offline at startup recovers what it owed when it finally connects.

Two kinds of already-committed work wait for that transport:

* final replies a previous gateway process left in the delivery ledger — the startup sweep claims
  dead-owner rows only for a platform it has an adapter for, so an offline bot's rows stay
  ``pending`` (and must not be claimed by any other bot);
* queued native admissions (the durable FIFO) — their route preflight refuses without the bot
  (``check_native_route``: no adapter, ``not_found``), so they stay ``queued``.

Both are recovered on the connection that finally provides the bot, exactly once, and only for
that bot's own ledger rows. Fake adapters and a temporary store: no Discord, no network.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from persistence_assembly import profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle  # noqa: F401
from tests.waiting import async_wait_until


@pytest.fixture(autouse=True)
def _fresh_db(tmp_path, monkeypatch):
    """Isolated ledger store per test (the autouse home isolation redirects the rest)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    yield


def _record(oid, *, platform="discord", chat_id="chan-1", thread_id=None,
            content="the final answer", adapter_profile=None):
    dl.record_obligation(
        obligation_id=oid, session_key=f"agent:main:{platform}:chat:{chat_id}", platform=platform,
        chat_id=chat_id, thread_id=thread_id, content=content, adapter_profile=adapter_profile,
    )


def _orphan(oid):
    """Make the row look like it belongs to a gateway process that is gone."""
    _holder()._execute_write(lambda conn: conn.execute(
        "UPDATE delivery_obligations SET owner_pid=999999999, owner_started_at=1 WHERE obligation_id=?",
        (oid,)))


def _holder():
    return raw_holder(storage_handle(dl._scope().profile_dir))


def _row(oid):
    with _holder()._read_ctx() as conn:
        row = conn.execute(
            "SELECT state, attempts FROM delivery_obligations WHERE obligation_id=?", (oid,)).fetchone()
    return None if row is None else {"state": row[0], "attempts": row[1]}


def _adapter(platform, *, degraded=False):
    adapter = SimpleNamespace(
        platform=platform,
        send_path_degraded=degraded,
        send=AsyncMock(return_value=SendResult(success=True, message_id="sent-1")),
        edit_message=AsyncMock(return_value=SendResult(success=True, message_id="sent-1")),
        send_typing=AsyncMock(),
        get_chat_info=AsyncMock(return_value={"id": "chan-1"}),
    )
    return adapter


def _runner(tmp_path, monkeypatch):
    """The boot shape: fresh process, no adapters yet (every platform still offline)."""
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(sessions_dir=tmp_path / "sessions")
    runner.adapters = {}
    runner._profile_adapters = {}
    runner.delivery_router = SimpleNamespace(adapters=runner.adapters)
    runner._failed_platforms = {}
    runner._active_profile_name = lambda: "default"
    runner._sync_voice_mode_state_to_adapter = Mock()
    runner._bind_voice_input_callback = Mock()
    runner._update_platform_runtime_status = Mock()
    runner._schedule_restart_notice_replay = Mock()
    runner._schedule_resume_pending_sessions = Mock()
    session_store = MagicMock()
    session_store.clear_resume_pending = AsyncMock()
    session_store._store = None
    runner.session_store = None
    runner._async_session_store = session_store
    monkeypatch.setattr("gateway.channel_directory.build_channel_directory", AsyncMock())
    return runner


async def _connect(runner, platform, adapter):
    """Publish a freshly reconnected bot the way the reconnect watcher does."""
    runner._failed_platforms[platform] = {}
    await runner._install_reconnected_adapter(platform, adapter)


@pytest.mark.asyncio
async def test_late_discord_connection_redelivers_its_previous_owner_reply_once(tmp_path, monkeypatch):
    _record("discord-dead")
    _orphan("discord-dead")
    _record("other-platform", platform="slack", chat_id="C2")
    _orphan("other-platform")
    runner = _runner(tmp_path, monkeypatch)

    # Startup with the Discord bot offline: no adapter to claim its rows for, and the sweep must not
    # spend their attempts on someone else's bot.
    assert await runner._claim_pending_obligations() == []
    assert _row("discord-dead") == {"state": "pending", "attempts": 0}

    # A multiplexed gateway's other profile has its own bot up by now and still owes a reply of its
    # own (its claim was released for that bot's reconnect): this bot's recovery must not take it.
    routed = _adapter(Platform.DISCORD)
    runner._profile_adapters = {"routed": {Platform.DISCORD: routed}}
    _record("other-profile", chat_id="chan-9", adapter_profile="routed")
    _orphan("other-profile")

    adapter = _adapter(Platform.DISCORD)
    await _connect(runner, Platform.DISCORD, adapter)

    adapter.send.assert_awaited_once()
    assert adapter.send.await_args.kwargs["chat_id"] == "chan-1"
    assert _row("discord-dead")["state"] == "delivered"
    # This bot's recovery claimed its own rows only: another platform's and another profile's
    # previous-owner rows are still owed to their own bots.
    assert _row("other-platform") == {"state": "pending", "attempts": 0}
    assert _row("other-profile") == {"state": "pending", "attempts": 0}
    routed.send.assert_not_awaited()

    # A repeated reconnect must not deliver it a second time.
    await _connect(runner, Platform.DISCORD, adapter)
    adapter.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_late_discord_connection_marks_a_crash_left_send_as_recovered(tmp_path, monkeypatch):
    """The send that was in flight when the old process died may have reached the platform, so the
    late connection redelivers it with the ledger's recovered marker (existing outbox semantics)."""
    _record("discord-attempting", chat_id="chan-2")
    dl.mark_attempting("discord-attempting")
    _orphan("discord-attempting")
    runner = _runner(tmp_path, monkeypatch)
    assert await runner._claim_pending_obligations() == []

    adapter = _adapter(Platform.DISCORD)
    await _connect(runner, Platform.DISCORD, adapter)

    adapter.send.assert_awaited_once()
    assert adapter.send.await_args.kwargs["content"] == dl.RECOVERED_MARKER + "the final answer"
    assert _row("discord-attempting")["state"] == "delivered"


@pytest.mark.asyncio
async def test_late_discord_connection_runs_the_admission_that_was_waiting_for_it(tmp_path, monkeypatch):
    """A native admission committed while the bot was down has no route until it connects: startup
    recovery leaves it queued, and the connection that arrives later runs it, once."""
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_gateway_native_sessions
    from gateway.session_authority import admission_row, initialize_session_authority
    from gateway.session_results import execution_result
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    config = GatewayConfig(sessions_dir=tmp_path / "sessions")
    turns = []

    def adapter():
        bot = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))
        sent = []

        async def send(chat_id, content, reply_to=None, metadata=None):
            sent.append(content)
            return SendResult(success=True, message_id=f"sent-{len(sent)}")
        monkeypatch.setattr(bot, "send", send)
        bot.sent = sent
        return bot

    def stub_turn(runner):
        async def turn(event, *_args, **_kwargs):
            turns.append(event.text)
            execution_result.get()["result"] = {"final_response": f"reply to {event.text}", "messages": []}
            return f"reply to {event.text}"
        monkeypatch.setattr(runner, "_handle_message_with_agent", turn)

    def rows(authority, sid):
        return [admission_row(row) for row in
                authority.persistence.admissions.list(session_id=sid, pending_only=False)]

    # Boot 1: the conversation exists, then a message is admitted as the process stops before its
    # turn runs: it stays queued for whichever transport answers it next.
    runner = GatewayRunner(config)
    stub_turn(runner)
    live = adapter()
    runner.adapters = {Platform.DISCORD: live}
    runner._wire_adapter_handlers(live)
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="boot-1")
    source = live.build_source(chat_id="42", chat_type="dm", user_id="42")
    sid = runner.session_store.get_or_create_session(source).session_id
    authority._schedule = lambda ref: None
    await authority.admit_native(MessageEvent(text="queued before the connection", source=source, message_id="m-1"))
    assert [row["status"] for row in rows(authority, sid)] == ["queued"]
    authority.persistence.close()
    assert turns == []

    # Boot 2: the bot is offline. Startup recovery has no adapter to bind the queued row to.
    restarted = GatewayRunner(config)
    stub_turn(restarted)
    monkeypatch.setattr(restarted, "_schedule_restart_notice_replay", lambda: None)

    async def no_hosted(_runner):
        return None
    monkeypatch.setattr("gateway.session_hosted_service.ensure_hosted_service", no_hosted)
    cold = await initialize_session_authority(restarted, profile_id="default", instance_id="boot-2")
    try:
        assert set((await recover_gateway_native_sessions(restarted)).values()) == {"not_found"}
        assert turns == []
        assert [row["status"] for row in rows(cold, sid)] == ["queued"]

        late = adapter()
        restarted._wire_adapter_handlers(late)
        await _connect(restarted, Platform.DISCORD, late)

        await async_wait_until(lambda: late.sent, what="the queued admission answered on the late connection")
        assert turns == ["queued before the connection"]
        assert late.sent == ["reply to queued before the connection"]
        live.sent.clear()
        assert [row["status"] for row in rows(cold, sid)] == ["terminal"]
        # A repeated reconnect has nothing left to run: the admission settled.
        await _connect(restarted, Platform.DISCORD, late)
        assert late.sent == ["reply to queued before the connection"]
        assert live.sent == []
    finally:
        cold.persistence.close()
