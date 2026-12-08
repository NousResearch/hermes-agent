"""BIT-2242 / BIT-2246: the Buzz adapter tells the gateway when a silence marker may stand.

Without ``reply_expected`` every admitted Buzz message counted as owed, so a Hermes agent that
correctly stayed silent on a status post in its own thread got a visible "returned only a silence
marker" warning published for it. The rule is Slack's: addressed messages keep the warning; a post
p-tagged to someone else lets the silence stand; with ``thread_followup_silence`` on, so does any
unaddressed reply inside a thread; DMs and unaddressed top-level posts keep upstream's warning.
"""

from unittest.mock import AsyncMock

import pytest

from gateway.response_filters import silence_allowed
from tests.gateway.test_buzz_adapter import (
    AGENT_PUBKEY,
    CHANNEL,
    OTHER_PUBKEY,
    SELF_PUBKEY,
    _ScriptedCli,
    _make_adapter,
)

OWNER_PUBKEY = "d" * 64
THIRD_PUBKEY = "e" * 64


def _ev(event_id, *, content, pubkey=OTHER_PUBKEY, created_at=100, root=None, p=(), auth_owner=None):
    tags = [["h", CHANNEL]]
    if root:
        tags += [["e", root, "", "root"], ["e", root, "", "reply"]]
    tags += [["p", x] for x in p]
    if auth_owner:
        tags.append(["auth", auth_owner, "", "f" * 128])
    return {"id": event_id, "pubkey": pubkey, "content": content, "created_at": created_at, "kind": 9, "tags": tags}


OWN_ROOT = _ev("own-root", content="QA REQUEST for my PR", pubkey=SELF_PUBKEY, created_at=10)


def _capturing(extra=None):
    a = _make_adapter(extra)
    a._dispatched = []

    async def capture(**kwargs):
        a._dispatched.append(kwargs)

    a._dispatch_message = capture
    a._message_handler = AsyncMock()
    a._channel_state[CHANNEL] = a._new_channel_state("group")
    return a


@pytest.fixture
def adapter():
    return _capturing()


@pytest.fixture
def followup_silent():
    return _capturing({"thread_followup_silence": True})


async def _poll(adapter, *events):
    cli = _ScriptedCli()
    cli.script("messages", "get", [OWN_ROOT, *events])
    adapter._run_cli = cli
    await adapter._poll_channel(CHANNEL)
    return {d["message_id"]: d["reply_expected"] for d in getattr(adapter, "_dispatched", [])}


@pytest.mark.asyncio
class TestReplyExpected:
    async def test_mention_in_own_thread_expects_reply(self, adapter):
        got = await _poll(adapter, _ev("m", content="@Chip please fix it", root="own-root", created_at=11))
        assert got == {"m": True}

    async def test_p_tag_to_self_expects_reply_even_with_others(self, adapter):
        got = await _poll(adapter, _ev("h", content="hop: QA FAILED", root="own-root", p=[SELF_PUBKEY, THIRD_PUBKEY],
                                       pubkey=AGENT_PUBKEY, auth_owner=OWNER_PUBKEY, created_at=11))
        assert got == {"h": True}

    async def test_reply_addressed_to_someone_else_may_stay_silent(self, adapter):
        # CJ's handoff to another agent, posted in a thread this agent started.
        got = await _poll(adapter, _ev("x", content="@Claude create a ticket", root="own-root", p=[THIRD_PUBKEY], created_at=11))
        assert got == {"x": False}

    async def test_untagged_human_follow_up_keeps_the_warning(self, adapter):
        # Default (opt-in off): Slack's rule, the gateway keeps its fallback.
        got = await _poll(adapter, _ev("u", content="and the other one?", root="own-root", created_at=11))
        assert got == {"u": None}

    async def test_untagged_agent_status_keeps_the_warning_by_default(self, adapter):
        # No sender-based rule: an agent's owner ``auth`` tag changes nothing (BIT-2246 dropped it).
        got = await _poll(adapter, _ev("s", content="Passed BIT-1 at abc.", root="own-root", pubkey=AGENT_PUBKEY,
                                       auth_owner=OWNER_PUBKEY, created_at=11))
        assert got == {"s": None}

    async def test_thread_followup_silence_lets_unaddressed_replies_stay_silent(self, followup_silent):
        got = await _poll(followup_silent,
                          _ev("s", content="Passed BIT-1 at abc.", root="own-root", pubkey=AGENT_PUBKEY,
                              auth_owner=OWNER_PUBKEY, created_at=11),
                          _ev("u", content="and the other one?", root="own-root", created_at=12),
                          _ev("m", content="@Chip fix it", root="own-root", created_at=13))
        assert got == {"s": False, "u": False, "m": True}

    async def test_mention_only_event_tag_is_not_a_thread_reply(self, followup_silent):
        event = _ev("q", content="What does this mean?", created_at=11)
        event["tags"].append(["e", OWN_ROOT["id"], "", "mention"])
        assert await _poll(followup_silent, event) == {"q": None}

    async def test_thread_followup_silence_accepts_env_style_strings(self):
        for raw, want in (("true", False), ("1", False), ("no", None), ("", None)):
            a = _capturing({"thread_followup_silence": raw})
            got = await _poll(a, _ev("u", content="and the other one?", root="own-root", created_at=11))
            assert got == {"u": want}, raw

    async def test_unaddressed_top_level_still_gated(self, adapter):
        assert await _poll(adapter, _ev("t", content="status", pubkey=AGENT_PUBKEY, auth_owner=OWNER_PUBKEY, created_at=11)) == {}

    async def test_dm_keeps_the_warning(self, followup_silent):
        followup_silent._channel_state[CHANNEL]["chat_type"] = "dm"
        got = await _poll(followup_silent, _ev("d", content="status", pubkey=AGENT_PUBKEY, auth_owner=OWNER_PUBKEY,
                                               p=[THIRD_PUBKEY], root="own-root", created_at=11))
        assert got == {"d": None}

    async def test_free_channel_top_level_posts(self):
        # require_mention off: a top-level post to someone else may stay silent; an untagged one keeps
        # the warning even with the thread opt-in on, because it is not a reply in a thread.
        a = _capturing({"require_mention": False, "thread_followup_silence": True})
        got = await _poll(a, _ev("f", content="@Claude look", p=[THIRD_PUBKEY], created_at=11),
                          _ev("g", content="anyone?", created_at=12))
        assert got == {"f": False, "g": None}


@pytest.mark.asyncio
async def test_reply_expected_reaches_the_message_event_and_the_silence_rule():
    a = _make_adapter({"thread_followup_silence": True})
    a._channel_state[CHANNEL] = a._new_channel_state("group")
    seen = []

    async def handle(event):
        seen.append(event)

    a.handle_message = handle
    a._message_handler = AsyncMock()
    a.send_reaction = AsyncMock(return_value=True)
    await _poll(a, _ev("s", content="Passed BIT-1 at abc.", root="own-root", pubkey=AGENT_PUBKEY,
                       auth_owner=OWNER_PUBKEY, created_at=11),
                _ev("m", content="@Chip fix it", root="own-root", created_at=12),
                _ev("u", content="and the other one?", root="own-root", created_at=13))
    by_id = {e.message_id: e for e in seen}
    assert [by_id[k].reply_expected for k in ("s", "m", "u")] == [False, True, False]
    # The gateway keeps the silence for the two unaddressed replies and warns for the mention.
    assert [silence_allowed(None, by_id[k].reply_expected) for k in ("s", "m", "u")] == [True, False, True]
