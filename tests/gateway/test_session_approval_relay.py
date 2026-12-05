"""Approval prompts of an unwatched producer turn reach someone who can answer, or fail closed now.

A producer admission into a local chat (a peer's ``hermes peer run`` / ``peer dm`` into the profile's
Bot Chat, another bot's DM, a plugin injection, a heartbeat) runs in the owner's FIFO. Its approval
prompt reached only the chat's attached viewers; with none attached (a headless host) the local
adapter acknowledged it silently and the turn waited out ``approvals.timeout`` before the gate said
BLOCKED. Clarify already declines at once there (``LocalSessionAdapter._unanswerable_clarify``).
The rules pinned here:

- with no ``session:approve`` viewer attached, the OWNING profile's own Telegram home gets a button
  card (never a typed ``/approve`` text) keyed on the chat's request, and a tap answers that request;
- without such a card (no Telegram, no home channel, a failed send, a secondary profile without a
  bot of its own) the prompt fails closed at once instead of waiting, and no other bot is used;
- an attached approver still gets the stream prompt, and a viewer's own turn still waits for its
  author (clarify parity): nothing goes to Telegram for either.

The turns run through the real door (``admit_peer_turn`` → the Bot Chat FIFO → ``execute_admission``);
the handler raises the approval the way a turn's agent thread does (``TurnRunner`` + its registered
notifier + ``_await_gateway_decision``). Telegram is the real adapter over a recording fake bot.
"""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from tests.waiting import async_wait_until

AUTHOR = {"id": "bot:peer", "name": "PeerBot", "is_bot": True}
HOME_CHAT = "4242"  # the owner's Telegram DM with this profile's bot
PROMPT = {"command": "rm -rf /srv/build", "description": "recursive delete",
          "pattern_key": "recursive delete", "pattern_keys": ["recursive delete"]}


class _Bot:
    """python-telegram-bot's ``Bot`` as far as the adapter's send path uses it; nothing leaves."""

    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    async def send_message(self, **kwargs):
        self.sent.append(kwargs)
        if self.fail:
            raise RuntimeError("Bad Request: chat not found")
        return SimpleNamespace(message_id=100 + len(self.sent), chat_id=kwargs.get("chat_id"))

    def __getattr__(self, name):  # typing indicators, edits: accepted, never sent anywhere
        return AsyncMock()


def _telegram(bot=None):
    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    adapter._bot = bot or _Bot()
    adapter._app = MagicMock()
    return adapter


def _cards(bot):
    return [m for m in bot.sent if m.get("reply_markup") is not None]


def _card_id(adapter, route):
    """The short id the card's buttons carry (``ea:<choice>:<id>``), mapped to the session it answers."""
    [approval_id] = [i for i, key in adapter._approval_state.items() if key == route]
    return approval_id


def _pending(route):
    from approval.gate import list_gateway_approvals
    return list_gateway_approvals(route)


def _release_waits(route):
    """Deny whatever the test left pending, so its turn ends before the store closes."""
    from approval import gate as A
    with A._lock:
        for entry in A._gateway_queues.get(route, []):
            entry.result = "deny"
            entry.event.set()


def _wait_in_turn_thread(turn, route, notify=None):
    """What the turn's agent thread does: its notifier is registered for the chat's key, and the
    dangerous-command gate hands the prompt to it. ``(decision, seconds waited)``."""
    from approval import context as approval_context
    from approval import gate as A
    from approval.gateway_wait import _await_gateway_decision
    from gateway.run_turn_runner_approval_transport import approval_transport

    token = approval_context.set_current_session_key(route)
    A.register_gateway_notify(route, notify or approval_transport(turn))
    started = time.monotonic()
    try:
        return _await_gateway_decision(route, A._gateway_notify_cb(route), dict(PROMPT)), time.monotonic() - started
    finally:
        A.unregister_gateway_notify(route)
        approval_context.reset_current_session_key(token)


@pytest_asyncio.fixture
async def bot_chat(tmp_path, monkeypatch):
    from approval import context as approval_context
    from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
    from gateway.platforms.api_server_bot_chat import admit_peer_turn
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor, Submission
    from gateway.session_local import create_local_session
    from gateway.session_local_title import title_new_session
    from gateway.turn_context import TurnContext

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", HOME_CHAT)
    # Long enough that a fail-fast is unmistakable, short enough that the unfixed wait ends the test.
    timeout = {"s": 8}
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: timeout["s"])
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    owner = SessionActor("uid:1000", "default", frozenset(
        {"session:create", "session:read", "session:submit", "session:approve"}), "native")
    ref = create_local_session(authority, owner, {"request_id": "bot", "source": "gui", "cwd": str(tmp_path),
                                                  "model": "fixture", "toolsets": []})
    title_new_session(authority, ref, "Bot Chat")
    live = authority.sessions[ref.session_id]
    outcomes = {}

    async def handle(event):
        # The wiring ``_run_agent_inner`` binds for a turn (``_run_agent_bind_turn_wiring``).
        ctx = TurnContext(source=event.source, session_key=event.metadata.get("gateway_session_key") or live.route,
                          session_id=event.metadata.get("gateway_session_id") or ref.session_id)
        ctx._loop_for_step = asyncio.get_running_loop()
        ctx.bind_status_adapter(lambda: runner._delivery_adapter_for(event.source))
        ctx._status_chat_id = event.source.chat_id
        outcomes[event.text] = await asyncio.to_thread(_wait_in_turn_thread, TurnRunner(runner, ctx), ctx.session_key)
        return "done"

    monkeypatch.setattr(runner, "_handle_message", handle)

    def with_telegram(*, home=True, bot=None):
        adapter = _telegram(bot)
        runner.adapters[Platform.TELEGRAM] = adapter
        runner.config.platforms[Platform.TELEGRAM] = PlatformConfig(
            enabled=True, token="test-token",
            home_channel=HomeChannel(platform=Platform.TELEGRAM, chat_id=HOME_CHAT, name="Owner") if home else None)
        return adapter

    async def peer_turn(text):
        admitted = await admit_peer_turn(runner, ref.session_id, text, AUTHOR)
        assert admitted is not None and admitted[1]["status"] in ("queued", "claimed"), admitted

    async def outcome(text, timeout_s=30):
        return await async_wait_until(lambda: outcomes.get(text), timeout=timeout_s, what=f"the turn {text!r}")

    async def attach_approver():
        return (await authority.attach(owner, ref)).subscription_id

    async def viewer_turn(text):
        await authority.submit(owner, Submission(text, ref, {"text": text}, "queue"))

    def settled():
        _release_waits(live.route)
        task = live.task
        return task is None or task.done()

    try:
        yield SimpleNamespace(
            runner=runner, authority=authority, ref=ref, owner=owner, live=live, timeout=timeout,
            with_telegram=with_telegram, peer_turn=peer_turn, outcome=outcome, attach_approver=attach_approver,
            viewer_turn=viewer_turn)
    finally:
        try:
            await async_wait_until(settled, timeout=30, what="every admitted turn to settle")
        finally:
            runner.session_store.close_all_db_handles()


async def _secondary_profile_without_its_own_bot(base, monkeypatch):
    """Multiplex: a secondary profile's chat runs a producer turn; only the PRIMARY has a Telegram
    bot and home. ``(decision, seconds waited, bots that could have sent)``."""
    from approval import context as approval_context
    from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import LocalSessionAdapter, create_local_session
    from gateway.turn_context import TurnContext

    monkeypatch.setenv("HERMES_HOME", str(base))
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 8)
    secondary = base / "profiles" / "second"
    secondary.mkdir(parents=True)
    runner = GatewayRunner(GatewayConfig(sessions_dir=base / "sessions"))
    primary_bot = _telegram()
    runner.adapters[Platform.TELEGRAM] = primary_bot
    runner.config.platforms[Platform.TELEGRAM] = PlatformConfig(
        enabled=True, token="primary", home_channel=HomeChannel(platform=Platform.TELEGRAM, chat_id=HOME_CHAT, name="Owner"))
    authority = await initialize_session_authority(runner, profile_id=str(secondary), instance_id="owner")
    runner._profile_adapters = {"second": {Platform.LOCAL: LocalSessionAdapter(authority)}}
    owner = SessionActor("uid:1000", str(secondary), frozenset({"session:create", "session:read", "session:submit"}), "native")
    ref = create_local_session(authority, owner, {"request_id": "bot", "source": "gui", "cwd": str(base),
                                                  "model": "fixture", "toolsets": []})
    live = authority.sessions[ref.session_id]
    try:
        authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id="automation:" + live.route, session_id=ref.session_id,
            request_id="bot:dm", payload={"text": "hi", "local_automation_v1": {"identity": "bot:dm", "turn_author": AUTHOR}})
        assert authority.persistence.admissions.claim(epoch=authority.epoch, session_id=ref.session_id).status == "started"
        ctx = TurnContext(source=live.source, session_key=live.route, session_id=ref.session_id)
        ctx._loop_for_step = asyncio.get_running_loop()
        ctx.bind_status_adapter(lambda: authority.runner._delivery_adapter_for(live.source) or LocalSessionAdapter(authority))
        ctx._status_chat_id = live.source.chat_id
        decision, elapsed = await asyncio.to_thread(_wait_in_turn_thread, TurnRunner(runner, ctx), live.route)
    finally:
        _release_waits(live.route)
        runner.session_store.close_all_db_handles()
    return decision, elapsed, [primary_bot]


@pytest.mark.asyncio
async def test_unwatched_producer_turn_approval_reaches_owning_profile_card_and_a_tap_answers_it(bot_chat):
    telegram = bot_chat.with_telegram()
    await bot_chat.peer_turn("clean the build dir")
    route = bot_chat.live.route
    await async_wait_until(lambda: route in telegram._approval_state.values(), timeout=15, what="the approval card")

    [card] = _cards(telegram._bot)
    assert str(card["chat_id"]) == HOME_CHAT
    assert "rm -rf /srv/build" in card["text"]
    # Labelled as the Bot Chat's turn and its author, so it is not mistaken for this DM's own request.
    assert "Bot Chat" in card["text"] and "PeerBot" in card["text"], card["text"]
    # Keyed on the Bot Chat's own request: the tap resolves exactly that pending approval.
    [pending] = _pending(route)
    assert telegram._approval_request_ids[_card_id(telegram, route)] == pending["request_id"]
    # Cards only: no typed ``/approve`` instructions went to the home chat.
    assert not [m for m in telegram._bot.sent if "approve" in str(m.get("text", "")) and m.get("reply_markup") is None]

    query = AsyncMock()  # what Telegram delivers when the owner presses "once" on the card
    query.data = f"ea:once:{_card_id(telegram, route)}"
    query.message = MagicMock(chat_id=int(card["chat_id"]), message_id=101)
    query.message.chat.type = "private"
    query.from_user = MagicMock(id=HOME_CHAT, first_name="Owner")
    await telegram._handle_callback_query(MagicMock(callback_query=query), MagicMock())
    decision, elapsed = await bot_chat.outcome("clean the build dir")
    assert decision["resolved"] is True and decision["choice"] == "once", decision
    assert elapsed < bot_chat.timeout["s"] / 2


@pytest.mark.asyncio
@pytest.mark.parametrize("setup", ["no_telegram", "no_home_channel", "card_send_fails", "secondary_profile"])
async def test_unwatched_producer_turn_approval_without_a_card_fails_closed_now(bot_chat, tmp_path, monkeypatch, setup):
    timeout_s = bot_chat.timeout["s"]
    if setup == "secondary_profile":
        decision, elapsed, bots = await _secondary_profile_without_its_own_bot(tmp_path / "multiplex", monkeypatch)
        # The primary's bot is never borrowed for another profile's prompt.
        assert [m for bot in bots for m in bot._bot.sent] == []
    else:
        bot = _Bot(fail=setup == "card_send_fails")
        if setup != "no_telegram":
            bot_chat.with_telegram(home=setup != "no_home_channel", bot=bot)
        await bot_chat.peer_turn("clean the build dir")
        decision, elapsed = await bot_chat.outcome("clean the build dir")
        # Nothing falls back to a typed ``/approve`` in the home chat: it would answer that chat's own
        # session, not this one.
        assert all(m.get("reply_markup") is not None for m in bot.sent), bot.sent
        assert (setup == "card_send_fails") == bool(bot.sent), bot.sent
    assert decision.get("notify_failed") is True and decision["resolved"] is False, decision
    assert elapsed < timeout_s / 2, f"waited {elapsed:.1f}s for a prompt nobody could see"


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["attached_approver", "viewer_own_turn"])
async def test_a_prompt_someone_attached_can_answer_never_goes_to_telegram(bot_chat, who):
    telegram = bot_chat.with_telegram()
    if who == "attached_approver":
        await bot_chat.attach_approver()
        await bot_chat.peer_turn("clean the build dir")
        pending = await async_wait_until(lambda: [p for _, p in bot_chat.live.controls.pending.values()
                                                  if p["kind"] == "approval"], timeout=30, what="the stream prompt")
        reply = await bot_chat.authority.respond(bot_chat.owner, bot_chat.ref, pending[0]["execution_generation"],
                                                 pending[0]["prompt_id"], {"choice": "deny"})
        assert reply["status"] == "resolved", reply
        decision, _ = await bot_chat.outcome("clean the build dir")
        assert decision["resolved"] is True and decision["choice"] == "deny", decision
    else:
        # A viewer's own (queued) turn whose viewer detached keeps waiting for its author, as clarify does.
        bot_chat.timeout["s"] = 3
        subscription = await bot_chat.attach_approver()
        await bot_chat.authority.detach(bot_chat.owner, subscription)
        await bot_chat.viewer_turn("typed, then detached")
        decision, elapsed = await bot_chat.outcome("typed, then detached")
        assert not decision.get("notify_failed") and decision["resolved"] is False, decision
        assert elapsed >= 2.5, f"the viewer's own turn stopped waiting after {elapsed:.1f}s"
    assert telegram._bot.sent == [], "a prompt an attached viewer could answer went to Telegram"
