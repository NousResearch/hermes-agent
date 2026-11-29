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


def test_ingress_drops_the_bot_reply_and_still_admits_the_human(monkeypatch, clock):
    from gateway.platforms.base import MessageEvent
    from gateway.authz_mixin import GatewayAuthorizationMixin

    runner = object.__new__(GatewayAuthorizationMixin)
    runner._bot_loop_guard = _guard(clock)
    runner._adapter_profile_for_source = lambda source: ""
    runner._under_authorization_profile = lambda source, call: call()

    def _event(user, text, is_bot):
        source = SessionSource(platform=Platform.MATTERMOST, chat_id=CHAT, chat_type="dm", user_id=user, is_bot=is_bot)
        return MessageEvent(text=text, message_id=text, source=source)

    first = _event(PEER, "question", True)
    assert runner._admit_bot_chain(first) is True
    runner._note_bot_reply(first.source)  # the turn's reply was delivered
    assert runner._admit_bot_chain(_event(PEER, "answer to your answer", True)) is False
    assert runner._admit_bot_chain(_event(HUMAN, "hi", False)) is True
    assert runner._admit_bot_chain(_event(PEER, "new question", True)) is True


def test_slack_chain_state_is_scoped_by_profile_channel_and_thread_root(clock):
    """A delivered reply in one Slack root must not mark another root/profile as reply-to-reply."""
    from gateway.platforms.base import MessageEvent
    from gateway.authz_mixin import GatewayAuthorizationMixin

    runner = object.__new__(GatewayAuthorizationMixin)
    runner._bot_loop_guard = _guard(clock)
    runner._adapter_profile_for_source = lambda source: source.profile or "default"
    runner._under_authorization_profile = lambda source, call: call()

    def _event(thread_root: str, *, profile: str = "default", text: str = "question"):
        source = SessionSource(
            platform=Platform.SLACK, chat_id="<channel>", chat_type="group",
            user_id=PEER, is_bot=True, thread_id=thread_root, profile=profile,
        )
        return MessageEvent(text=text, message_id=f"{thread_root}:{text}", source=source)

    first = _event("1000.000001")
    assert runner._admit_bot_chain(first) is True
    runner._note_bot_reply(first.source)

    assert runner._admit_bot_chain(_event("1000.000001", text="answer")) is False
    assert runner._admit_bot_chain(_event("2000.000002", text="independent root")) is True
    assert runner._admit_bot_chain(
        _event("1000.000001", profile="research", text="independent profile")) is True


def test_slack_rate_budget_remains_channel_scoped_across_thread_roots(clock):
    from gateway.authz_mixin import GatewayAuthorizationMixin

    runner = object.__new__(GatewayAuthorizationMixin)
    runner._bot_loop_guard = _guard(clock, max_events=1)
    runner._adapter_profile_for_source = lambda source: source.profile or "default"

    def _source(root):
        return SessionSource(
            platform=Platform.SLACK, chat_id="<channel>", chat_type="group",
            user_id=PEER, is_bot=True, thread_id=root, profile="default",
        )

    assert runner._admit_bot_message(_source("1000.000001")) is True
    assert runner._admit_bot_message(_source("2000.000002")) is False


def test_bot_users_marks_a_peer_on_a_platform_without_a_bot_flag():
    config = SimpleNamespace(extra={"bot_users": ["peer_bot", " other "]})
    assert configured_bot_user(config, "peer_bot") and configured_bot_user(config, "other")
    assert not configured_bot_user(config, HUMAN)
    assert configured_bot_user(SimpleNamespace(extra={"bot_users": "a,peer_bot"}), "peer_bot")
    assert not configured_bot_user(SimpleNamespace(extra={}), "peer_bot")
