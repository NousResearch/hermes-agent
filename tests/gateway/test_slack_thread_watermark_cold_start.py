"""Slack thread watermark on the cold-start turn, and thread context on long threads (#157082).

The first message in an existing thread has no session yet, so its watermark can't be written
when the thread is hydrated. It must still reach the session, so that the next turn (in the same
process or after a restart) injects what other apps posted in between. And thread context must
be the newest replies of a long thread, not the oldest page.
"""

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, PlatformConfig
from gateway.session import SessionStore
from tests.gateway.test_slack import SlackAdapter  # installs the slack SDK stand-in

CH, ROOT, TEAM, USER = "C123", "100.000", "T1", "U1"
WATERMARK_KEY = f"slack_thread_watermark:{CH}:{ROOT}"


def _thread(n_replies, bot_reply_ts=()):
    msgs = [{"ts": ROOT, "user": USER, "text": "root"}]
    for i in range(1, n_replies + 1):
        ts = f"100.{i:03d}"
        if ts in bot_reply_ts:
            msgs.append({"ts": ts, "bot_id": "B_OTHER", "subtype": "bot_message",
                         "username": "other-app", "text": f"bot update {i}"})
        else:
            msgs.append({"ts": ts, "user": USER, "text": f"reply {i}"})
    return msgs


def _slack_replies(messages, *, page_cap=200, repeat_root=False):
    """Emulate conversations.replies: oldest-first pages of ``limit``, with a cursor."""
    async def _replies(channel, ts, limit, inclusive=True, cursor=None, **kw):
        start = int(cursor) if cursor else 0
        end = start + min(limit, page_cap)
        more = end < len(messages)
        page = messages[start:end]
        if repeat_root and start:
            page = [messages[0], *page]
        result = {"ok": True, "messages": page,
                  "response_metadata": {"next_cursor": str(end) if more else ""}}
        if not repeat_root:
            result["has_more"] = more
        return result
    return _replies


def _adapter():
    a = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.users_info = AsyncMock(return_value={"user": {
        "is_bot": False, "profile": {"display_name": "Test User"}, "real_name": "Test User"}})
    a._bot_user_id = "U_BOT"
    a._running = True
    a.handle_message = AsyncMock()
    return a


@pytest.fixture
def slack():
    return _adapter()


@pytest.fixture
def store(slack, tmp_path):
    s = SessionStore(tmp_path / "sessions", GatewayConfig())
    slack.set_session_store(s)
    yield s
    s.close_all_db_handles()


async def _turn(slack, ts, mentioned=False):
    return await slack._hydrate_thread_context(
        channel_id=CH, event_thread_ts=ROOT, ts=ts, user_id=USER, team_id=TEAM,
        is_thread_reply=True, is_mentioned=mentioned, is_dm=False)


def _create_session(slack, store):
    """What the gateway does after the adapter hands over the cold-start message."""
    return store.get_or_create_session(slack.build_source(
        chat_id=CH, chat_type="group", user_id=USER, thread_id=ROOT, scope_id=TEAM))


@pytest.mark.asyncio
@pytest.mark.parametrize("restart_between_turns", [False, True])
async def test_app_post_between_first_and_second_turn_is_injected(slack, store, restart_between_turns, request):
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(2))
    ctx1, _, _ = await _turn(slack, "100.002")  # cold start: no session yet
    assert ctx1 and "reply 1" in ctx1
    entry = _create_session(slack, store)

    if restart_between_turns:
        store.close_all_db_handles()
        store = SessionStore(store.sessions_dir, GatewayConfig())
        request.addfinalizer(store.close_all_db_handles)
        slack = _adapter()
        slack.set_session_store(store)
    assert store.get_session_metadata(entry.session_key, WATERMARK_KEY, "") == "100.002"

    # Another app posts 100.003 (dropped under allow_bots=none), then a human replies 100.004.
    slack._app.client.conversations_replies.side_effect = _slack_replies(
        _thread(4, bot_reply_ts=("100.003",)))
    ctx2, _, _ = await _turn(slack, "100.004")
    assert ctx2 and "bot update 3" in ctx2
    assert "reply 1" not in ctx2  # only the delta, not the whole thread again
    assert store.get_session_metadata(entry.session_key, WATERMARK_KEY, "") == "100.004"


@pytest.mark.asyncio
async def test_second_turn_sees_the_watermark_immediately(slack, store):
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(2))
    await _turn(slack, "100.002")
    entry = _create_session(slack, store)

    slack._app.client.conversations_replies.side_effect = _slack_replies(
        _thread(4, bot_reply_ts=("100.003",)))
    slack._thread_context_cache.clear()
    ctx2, _, _ = await _turn(slack, "100.004")
    assert ctx2 and "bot update 3" in ctx2
    assert store.get_session_metadata(entry.session_key, WATERMARK_KEY, "") == "100.004"
    await _turn(slack, "100.003")  # late event may not wind back the watermark
    assert store.get_session_metadata(entry.session_key, WATERMARK_KEY, "") == "100.004"


@pytest.mark.asyncio
async def test_later_turns_skip_the_fetch_once_the_watermark_is_stored(slack, store):
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(2))
    await _turn(slack, "100.002")
    _create_session(slack, store)
    await _turn(slack, "100.003")
    calls = slack._app.client.conversations_replies.call_count
    await _turn(slack, "100.004")
    assert slack._app.client.conversations_replies.call_count == calls


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_root,page_cap", [(False, 200), (True, 4), (False, 4)])
async def test_thread_context_keeps_the_newest_replies(slack, store, repeat_root, page_cap):
    slack._app.client.conversations_replies.side_effect = _slack_replies(
        _thread(52), repeat_root=repeat_root, page_cap=page_cap)
    ctx = await slack._fetch_thread_context(
        channel_id=CH, thread_ts=ROOT, current_ts="100.050", team_id=TEAM)
    assert ctx.count("root") == 1
    assert re.findall(r"reply (\d+)", ctx) == [str(i) for i in range(20, 50)]


@pytest.mark.asyncio
async def test_watermark_delta_on_a_long_thread(slack, store):
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(50))
    delta = await slack._fetch_thread_context(
        channel_id=CH, thread_ts=ROOT, current_ts="100.050", team_id=TEAM,
        after_ts="100.040", force_refresh=True)
    assert "reply 41" in delta and "reply 49" in delta
    assert "reply 40" not in delta


@pytest.mark.asyncio
async def test_short_thread_is_one_call(slack, store):
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(5))
    await slack._fetch_thread_context(
        channel_id=CH, thread_ts=ROOT, current_ts="100.005", team_id=TEAM)
    assert slack._app.client.conversations_replies.call_count == 1


@pytest.mark.asyncio
async def test_wake_check_cache_never_duplicates_the_trigger(slack):
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(50))
    await slack._fetch_thread_context(CH, ROOT, "", TEAM)
    ctx = await slack._fetch_thread_context(CH, ROOT, "100.050", TEAM)
    assert re.findall(r"reply (\d+)", ctx) == [str(i) for i in range(20, 50)]
    assert slack._app.client.conversations_replies.call_count == 2  # two pages, not two fetches


@pytest.mark.asyncio
async def test_cold_dm_persists_on_its_own_route(slack, store):
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(2))
    await slack._hydrate_thread_context(
        channel_id="G123", event_thread_ts=ROOT, ts="100.002", user_id=USER, team_id=TEAM,
        is_thread_reply=True, is_mentioned=False, is_dm=True)
    entry = store.get_or_create_session(slack.build_source(
        chat_id="G123", chat_type="dm", user_id=USER, thread_id=ROOT, scope_id=TEAM))
    assert store.get_session_metadata(entry.session_key, f"slack_thread_watermark:G123:{ROOT}") == "100.002"


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", ["", "stuck"])
async def test_incomplete_delta_does_not_consume_the_gap(slack, store, cursor):
    entry = _create_session(slack, store)
    store.set_session_metadata(entry.session_key, WATERMARK_KEY, "100.002")
    slack._app.client.conversations_replies.return_value = {
        "ok": True, "messages": _thread(3), "has_more": True,
        "response_metadata": {"next_cursor": cursor}}
    ctx, _, _ = await _turn(slack, "100.050")
    assert not ctx
    assert store.get_session_metadata(entry.session_key, WATERMARK_KEY) == "100.002"
    slack._app.client.conversations_replies.side_effect = _slack_replies(_thread(51))
    ctx, _, _ = await _turn(slack, "100.051")
    assert "reply 49" in ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("prime,trigger,hit", [
    ("", 50, False), ("100.010", 50, False), ("100.050", 50, True),
    ("100.051", 50, False), ("100.015", 10, True), ("", 85, True),
])
async def test_cold_turn_requires_a_complete_predecessor_window(slack, store, prime, trigger, hit):
    api = slack._app.client.conversations_replies
    api.side_effect = _slack_replies(_thread(85))
    await slack._fetch_thread_context(CH, ROOT, prime, TEAM)
    calls = api.await_count
    ts = f"100.{trigger:03d}"
    ctx, _, _ = await _turn(slack, ts, mentioned=True)
    entry = _create_session(slack, store)
    assert list(map(int, re.findall(r"reply (\d+)", ctx))) == list(range(max(1, trigger - 30), trigger))
    assert store.get_session_metadata(entry.session_key, WATERMARK_KEY) == ts
    assert (api.await_count == calls) is hit


@pytest.mark.asyncio
async def test_failed_cold_refetch_leaves_gap_for_next_turn(slack, store):
    api = slack._app.client.conversations_replies
    api.side_effect = _slack_replies(_thread(85))
    await slack._fetch_thread_context(CH, ROOT, "", TEAM)
    api.side_effect = TimeoutError()
    ctx, _, _ = await _turn(slack, "100.050", mentioned=True)
    entry = _create_session(slack, store)
    assert not ctx
    assert not store.get_session_metadata(entry.session_key, WATERMARK_KEY, "")
    api.side_effect = _slack_replies(_thread(85))
    ctx, _, _ = await _turn(slack, "100.051")
    assert "reply 49" in ctx
    assert store.get_session_metadata(entry.session_key, WATERMARK_KEY) == "100.051"
