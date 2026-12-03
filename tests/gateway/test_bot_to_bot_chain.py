"""Bot-to-bot exchanges end (#137027): the messaging gateway's chain rules (``BotLoopGuard.chain_admit``).
The Bot Mode hop cap is ``tests/agent/test_bot_chain.py``; the tool entry ``tests/tools/test_bot_mode_dm_chain.py``.

Two Hermes gateways DMing each other on Mattermost ran 17 h because every inbound bot message
produced an outbound one (runtime notices included) and nothing counted the exchange.
"""

import json
from types import SimpleNamespace

import pytest

from gateway.bot_loop_guard import BotLoopGuard, BotLoopGuardSettings, configured_bot_user, settings_from_config
from gateway.session import Platform, SessionSource

CHAT = "dm_peer"
PEER = "peer_bot"
HUMAN = "alice"


@pytest.fixture
def clock():
    state = {"t": 1_000.0}
    return SimpleNamespace(now=lambda: state["t"], advance=lambda s: state.__setitem__("t", state["t"] + s))


def _guard(clock, **overrides):
    settings = BotLoopGuardSettings(**{"max_events": 1000, "window_seconds": 60, "cooldown_seconds": 600, **overrides})
    return BotLoopGuard(settings=lambda: settings, clock=clock.now)


# --- messaging gateway chain rules -------------------------------------------------------------


def test_a_bot_ping_pong_stops_at_max_hops_and_a_human_message_starts_a_new_chain(clock):
    guard = _guard(clock, max_hops=3, bot_replies_expect_reply=True)
    verdicts = [guard.chain_admit(CHAT, PEER, f"ping {n}", is_bot=True)[0] for n in range(10)]
    assert verdicts == [True, True, True] + [False] * 7

    assert guard.chain_admit(CHAT, HUMAN, "keep going", is_bot=False) == (True, "human")
    assert guard.chain_admit(CHAT, PEER, "ping 10", is_bot=True) == (True, "ok")


def test_a_bot_answering_this_bots_reply_starts_no_turn_by_default(clock):
    """The default reply rule: our answer to a bot needs no answer, so its answer to that ends it."""
    guard = _guard(clock)
    assert guard.chain_admit(CHAT, PEER, "what is 2+2?", is_bot=True) == (True, "ok")
    guard.note_reply(CHAT, PEER)  # our "4" went out
    assert guard.chain_admit(CHAT, PEER, "thanks!", is_bot=True) == (False, "reply_to_reply")
    # Another bot in the same chat is a new ask, not a reply to our reply.
    assert guard.chain_admit(CHAT, "other_bot", "hello", is_bot=True) == (True, "ok")


def test_a_second_ask_before_any_reply_is_not_a_reply(clock):
    """Greptile 4467194010: admission is not an answer. A bot's follow-up while its first message waits
    (or after a turn that stayed silent) is a new ask, still capped by max_hops."""
    guard = _guard(clock, max_hops=3)
    assert guard.chain_admit(CHAT, PEER, "question", is_bot=True) == (True, "ok")
    assert guard.chain_admit(CHAT, PEER, "also this", is_bot=True) == (True, "ok")
    guard.note_reply(CHAT, PEER)
    assert guard.chain_admit(CHAT, PEER, "thanks", is_bot=True) == (False, "reply_to_reply")


def test_the_same_ask_repeated_inside_one_chain_is_one_hop(clock):
    guard = _guard(clock, bot_replies_expect_reply=True)
    assert guard.chain_admit(CHAT, PEER, "Interrupting current task", is_bot=True) == (True, "ok")
    assert guard.chain_admit(CHAT, "bot_b", "x", is_bot=True)[0] is True
    assert guard.chain_admit(CHAT, PEER, "  Interrupting   current task ", is_bot=True) == (False, "duplicate")


def test_chain_rules_follow_enabled_and_config(clock):
    off = BotLoopGuard(settings=lambda: BotLoopGuardSettings(enabled=False, max_hops=1), clock=clock.now)
    assert all(off.chain_admit(CHAT, PEER, "same", is_bot=True)[0] for _ in range(5))
    cfg = settings_from_config({"gateway": {"bot_loop_guard": {"max_hops": 7, "bot_replies_expect_reply": "yes"}}})
    assert (cfg.max_hops, cfg.bot_replies_expect_reply) == (7, True)
    assert settings_from_config({}).max_hops == 4 and settings_from_config({}).bot_replies_expect_reply is False


@pytest.mark.parametrize("reason", ["duplicate", "reply_to_reply", "max_hops"])
@pytest.mark.parametrize("window_seconds", [60, 3600])
def test_refused_bot_messages_do_not_extend_chain_cooldown(clock, reason, window_seconds):
    """Regression for #154840: repeated refusals must not keep an expired exchange alive."""
    guard = _guard(clock, max_hops=1, window_seconds=window_seconds)
    assert guard.chain_admit(CHAT, PEER, "question", is_bot=True) == (True, "ok")
    if reason == "reply_to_reply":
        guard.note_reply(CHAT, PEER)
    text = "question" if reason == "duplicate" else "new question"
    for seconds in (200, 200, 199):
        clock.advance(seconds)
        assert guard.chain_admit(CHAT, PEER, text, is_bot=True) == (False, reason)
    clock.advance(2)
    assert guard.chain_admit(CHAT, PEER, text, is_bot=True) == (True, "ok")


def test_an_admitted_bot_message_refreshes_chain_cooldown(clock):
    guard = _guard(clock, max_hops=2, bot_replies_expect_reply=True)
    assert guard.chain_admit(CHAT, PEER, "first", is_bot=True) == (True, "ok")
    clock.advance(500)
    assert guard.chain_admit(CHAT, PEER, "second", is_bot=True) == (True, "ok")
    clock.advance(101)
    assert guard.chain_admit(CHAT, PEER, "third", is_bot=True) == (False, "max_hops")
    clock.advance(500)
    assert guard.chain_admit(CHAT, PEER, "third", is_bot=True) == (True, "ok")


def test_refusals_leave_a_hold_in_charge_of_its_chain(clock):
    """A hold outlives the cooldown whatever was refused before it, and a hold that resets starts a fresh chain."""
    guard = _guard(clock, max_hops=1)
    assert guard.chain_admit(CHAT, PEER, "question", is_bot=True) == (True, "ok")
    guard.note_reply(CHAT, PEER)
    clock.advance(100)
    assert guard.chain_admit(CHAT, PEER, "follow-up", is_bot=True) == (False, "reply_to_reply")
    guard.hold(CHAT)
    clock.advance(5_000)  # far past cooldown_seconds: the sweep must keep the open-ended hold
    assert guard.chain_admit(CHAT, PEER, "still there?", is_bot=True) == (False, "held")
    guard.hold(CHAT, seconds=300)
    clock.advance(301)
    assert guard.chain_admit(CHAT, PEER, "limit reset?", is_bot=True) == (True, "ok")


@pytest.mark.asyncio
async def test_ingress_drops_the_bot_reply_and_still_admits_the_human(monkeypatch, clock):
    from gateway.platforms.base import MessageEvent
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._scale_to_zero_note_real_inbound = lambda: None

    async def _passthrough(event, source):
        return event
    runner._hm_pre_gateway_dispatch_hook = _passthrough
    runner._is_user_authorized_for_source = lambda source, **kw: True
    runner._bot_loop_guard = _guard(clock)
    runner._adapter_profile_for_source = lambda source: ""

    def _event(user, text, is_bot):
        source = SessionSource(platform=Platform.MATTERMOST, chat_id=CHAT, chat_type="dm", user_id=user, is_bot=is_bot)
        return MessageEvent(text=text, message_id=text, source=source)

    from gateway.session_ingress import executing_admission

    first = _event(PEER, "question", True)
    assert await runner._hm_admit_event(first) is not None
    runner._note_bot_reply(first.source)  # the turn's reply was delivered
    # The session authority executes the admitted row through the same handler: not a second hop.
    token = executing_admission.set(True)
    try:
        assert await runner._hm_admit_event(first) is not None
    finally:
        executing_admission.reset(token)
    assert await runner._hm_admit_event(_event(PEER, "answer to your answer", True)) is None
    assert await runner._hm_admit_event(_event(HUMAN, "hi", False)) is not None
    assert await runner._hm_admit_event(_event(PEER, "new question", True)) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_reason", ["billing", "auth_permanent"])
async def test_a_billing_or_auth_failure_holds_bot_turns_until_a_human_writes(monkeypatch, clock, failure_reason):
    """#143940: after a turn fails on a 402 or a dead credential, a bot's message (here: another
    profile's echo of its own 402 reply) starts no turn, however long it waits, until a human writes."""
    from gateway.platforms.base import MessageEvent
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._scale_to_zero_note_real_inbound = lambda: None

    async def _passthrough(event, source):
        return event
    runner._hm_pre_gateway_dispatch_hook = _passthrough
    runner._is_user_authorized_for_source = lambda source, **kw: True
    runner._bot_loop_guard = _guard(clock, bot_replies_expect_reply=True)
    runner._adapter_profile_for_source = lambda source: ""

    async def _delivered(*args):
        return True
    runner._hmwa_deliver_turn_response = _delivered

    def _event(user, text, is_bot):
        source = SessionSource(platform=Platform.MATTERMOST, chat_id=CHAT, chat_type="group", user_id=user, is_bot=is_bot)
        return MessageEvent(text=text, message_id=text, source=source)

    asked = _event(HUMAN, "summarise the thread", False)
    assert await runner._hm_admit_event(asked) is not None
    failed = {"failed": True, "failure_reason": failure_reason, "failure_retryable": False}
    await runner._deliver_turn_response_then_limit_offer(
        asked, asked.source, None, "k", 1, failed, [], "Billing or credits exhausted: HTTP 402", None, False)

    for n in range(3):
        assert await runner._hm_admit_event(_event(PEER, f"Billing or credits exhausted: HTTP 402 #{n}", True)) is None
        clock.advance(3600)  # the hold outlives every guard window
    assert await runner._hm_admit_event(_event(HUMAN, "topped up, go on", False)) is not None
    assert await runner._hm_admit_event(_event(PEER, "welcome back", True)) is not None

    # A human message admitted while the failing turn still ran resets the chain before the failure
    # holds it; that human's own turn succeeding (the account was fixed) ends the hold.
    await runner._deliver_turn_response_then_limit_offer(
        asked, asked.source, None, "k", 1, failed, [], "Billing or credits exhausted: HTTP 402", None, False)
    assert await runner._hm_admit_event(_event(PEER, "still out of credits?", True)) is None
    for unfinished in ({"failed": False, "completed": False}, {"failed": False, "completed": True, "interrupted": True}):
        await runner._deliver_turn_response_then_limit_offer(asked, asked.source, None, "k", 1, unfinished, [], "", None, False)
        assert await runner._hm_admit_event(_event(PEER, f"anyone? {unfinished}", True)) is None
    await runner._deliver_turn_response_then_limit_offer(
        asked, asked.source, None, "k", 1, {"failed": False, "completed": True}, [], "Done.", None, False)
    assert await runner._hm_admit_event(_event(PEER, "great, thanks", True)) is not None

    # A failure a retry can fix (rate limit) holds nothing.
    await runner._deliver_turn_response_then_limit_offer(
        asked, asked.source, None, "k", 1, {"failed": True, "failure_reason": "rate_limit", "failure_retryable": True},
        [], "rate limited", None, False)
    assert await runner._hm_admit_event(_event("bot_b", "still there?", True)) is not None


def test_a_usage_window_limit_holds_bot_turns_only_until_its_reset(clock):
    """A Nous usage-window 402 says when it resets: the hold ends then, with no human message.
    The result is the one the agent's billing path builds (``_billing_failure_result``)."""
    import time

    from agent.conversation_loop import _billing_failure_result
    from agent.error_classifier import ClassifiedError, FailoverReason

    guard = _guard(clock)
    limited = _billing_failure_result(
        classified=ClassifiedError(reason=FailoverReason.billing, status_code=402, retryable=False),
        summary="HTTP 402", messages=[], api_call_count=1, provider="nous", base_url="", model="m",
        usage_window=("You've hit your 5-hour limit.", time.time() + 600, None))
    assert (limited["failure_reason"], limited["failure_retryable"]) == ("billing", False)
    guard.settle_turn(CHAT, limited)
    assert guard.chain_admit(CHAT, PEER, "still limited?", is_bot=True) == (False, "held")
    clock.advance(601)
    assert guard.chain_admit(CHAT, PEER, "limit reset?", is_bot=True) == (True, "ok")


def test_bot_users_marks_a_peer_on_a_platform_without_a_bot_flag():
    config = SimpleNamespace(extra={"bot_users": ["peer_bot", " other "]})
    assert configured_bot_user(config, "peer_bot") and configured_bot_user(config, "other")
    assert not configured_bot_user(config, HUMAN)
    assert configured_bot_user(SimpleNamespace(extra={"bot_users": "a,peer_bot"}), "peer_bot")
    assert not configured_bot_user(SimpleNamespace(extra={}), "peer_bot")
