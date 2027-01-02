"""Regression: a link unfurl must not become a second user turn.

Reproduction (Snow/adminbot, 2026-08-22 02:23:30-31Z, channel C0BF1EYUA9H):

    02:23:30.718  listener=message      ts=...409.908499  dedup_hit=False
    02:23:30.737  listener=app_mention  ts=...409.908499  dedup_hit=True
    02:23:31.675  listener=message      ts=...411.012100  dedup_hit=False
                  subtype=message_changed          <-- LEAKED

The user posted ONE message containing two Slack permalinks. While the first
copy was still resolving those permalinks (several awaits against the Slack
API), Slack's link unfurl fired `message_changed` for the same message with a
*different* event ts. That ts legitimately misses `_dedup`, so the
`_processed_message_ts` guard is the only thing standing between it and a
duplicate turn — but that guard was only populated at the very END of
`_handle_slack_message`, i.e. after the in-flight work had finished.

Result: spurious "Interrupting current task" plus the same answer twice.

The fix claims the message ts immediately after the dedup check. These tests
pin the behaviour at that seam.
"""

import asyncio
import importlib
import sys
import time
from importlib.machinery import PathFinder
from types import ModuleType
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig


def _load_installed_package(name):
    if PathFinder.find_spec(name) is None:
        return None
    prefix = f"{name}."
    displaced = {
        m: sys.modules.pop(m)
        for m in tuple(sys.modules)
        if (m == name or m.startswith(prefix)) and not isinstance(sys.modules[m], ModuleType)
    }
    try:
        return importlib.import_module(name)
    except ImportError:
        sys.modules.update(displaced)
        return None


_load_installed_package("slack_bolt")
_load_installed_package("slack_sdk")

_slack_mod = importlib.import_module("plugins.platforms.slack.adapter")
SlackAdapter = _slack_mod.SlackAdapter

CHANNEL = "C0BF1EYUA9H"
TEAM = "T025KND0E"
ORIGINAL_TS = "1787365409.908499"
UNFURL_EVENT_TS = "1787365411.012100"
USER = "U0374GH838U"


def _make_adapter(delivered):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    adapter._bot_user_id = "U0BCLP7DB7B"

    async def _capture(event):
        delivered.append(event)

    adapter.handle_message = _capture
    return adapter


def _original_event():
    return {
        "type": "message",
        "user": USER,
        "text": "<@U0BCLP7DB7B> see https://example.com/a and https://example.com/b",
        "channel": CHANNEL,
        "channel_type": "channel",
        "ts": ORIGINAL_TS,
        "team": TEAM,
        "client_msg_id": "cmid-1",
    }


def _unfurl_event():
    """Slack's link-unfurl edit: same message, different event ts."""
    return {
        "type": "message",
        "subtype": "message_changed",
        "channel": CHANNEL,
        "channel_type": "channel",
        "team": TEAM,
        "ts": UNFURL_EVENT_TS,
        "event_ts": UNFURL_EVENT_TS,
        "message": {
            "type": "message",
            "user": USER,
            "text": "<@U0BCLP7DB7B> see https://example.com/a and https://example.com/b",
            "ts": ORIGINAL_TS,
            "client_msg_id": "cmid-1",
            "attachments": [{"title": "unfurled"}],
        },
    }


def _body():
    return {"team_id": TEAM, "event_id": "Ev0BRUTU4GP7"}


class TestUnfurlDuringInflightMessage:
    def test_unfurl_arriving_mid_flight_does_not_create_second_turn(self):
        """THE regression: unfurl lands while the original is still awaiting."""
        delivered = []
        adapter = _make_adapter(delivered)

        release = asyncio.Event()
        entered = asyncio.Event()
        calls = {"n": 0}

        async def _slow_user_name_resolve(*a, **k):
            # Stand in for the real in-flight work. In the production
            # reproduction the first copy was resolving TWO Slack permalinks
            # (~950ms) when the unfurl arrived. Any await AFTER the point
            # where the handler has committed to delivering the event
            # reproduces the same window; `_resolve_user_name` is such an
            # await and, unlike permalink resolution, it is reached for this
            # event shape on a plain channel message.
            #
            # Only the FIRST copy parks. Otherwise a leaked second copy would
            # block here too and the test would deadlock instead of reporting
            # the duplicate.
            calls["n"] += 1
            if calls["n"] == 1:
                entered.set()
                await release.wait()
            return "richard"

        adapter._resolve_user_name = _slow_user_name_resolve

        async def scenario():
            first = asyncio.create_task(
                adapter._handle_slack_message(_original_event(), _body())
            )
            # The test is only meaningful if the first copy really is parked
            # mid-handler when the unfurl lands.
            await asyncio.wait_for(entered.wait(), timeout=2.0)

            await asyncio.wait_for(
                adapter._handle_slack_message(_unfurl_event(), _body()),
                timeout=5.0,
            )

            release.set()
            await asyncio.wait_for(first, timeout=5.0)

        asyncio.run(scenario())

        assert len(delivered) == 1, (
            f"unfurl became a duplicate user turn ({len(delivered)} deliveries); "
            "this is the spurious-interrupt bug"
        )

    def test_unfurl_after_completion_still_suppressed(self):
        """Sequential case must keep working (the pre-existing guarantee)."""
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        async def scenario():
            await adapter._handle_slack_message(_original_event(), _body())
            await adapter._handle_slack_message(_unfurl_event(), _body())

        asyncio.run(scenario())
        assert len(delivered) == 1


class TestClaimDoesNotSwallowRealMessages:
    def test_a_different_message_is_unaffected(self):
        """Claiming one ts must not suppress an unrelated message."""
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        other = _original_event()
        other["ts"] = "1787365500.000100"
        other["client_msg_id"] = "cmid-2"

        async def scenario():
            await adapter._handle_slack_message(_original_event(), _body())
            await adapter._handle_slack_message(other, _body())

        asyncio.run(scenario())
        assert len(delivered) == 2

class TestClaimHelperBounded:
    def test_claim_map_is_evicted_oldest_first(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._PROCESSED_MESSAGE_TS_MAX = 10

        for i in range(25):
            adapter._remember_processed_message_ts(f"{i}.0")
            time.sleep(0.001)

        assert len(adapter._processed_message_ts) <= 10
        # newest survive, oldest evicted
        assert "24.0" in adapter._processed_message_ts
        assert "0.0" not in adapter._processed_message_ts

class TestClaimReleasedOnFailure:
    """A claim made by an invocation that raises must not swallow the turn.

    Trade-off pinned here: the entry-claim closes the unfurl race, but if the
    handler dies mid-enrichment while holding a fresh claim, a Slack retry or
    a user edit must still be able to re-drive the message. The wrapper in
    ``_handle_slack_message`` releases only claims taken by the failed
    invocation itself.
    """

    def test_failed_first_copy_releases_claim_so_edit_can_redrive(self):
        delivered = []
        adapter = _make_adapter(delivered)
        calls = {"n": 0}

        async def _flaky_user_name_resolve(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("slack api died mid-enrichment")
            return "richard"

        adapter._resolve_user_name = _flaky_user_name_resolve

        edit = _unfurl_event()
        edit["message"]["text"] = "<@U0BCLP7DB7B> edited text"
        edit["message"]["edited"] = {"user": USER, "ts": "1787365412.000000"}

        async def scenario():
            with pytest.raises(RuntimeError):
                await adapter._handle_slack_message(_original_event(), _body())
            # The failed invocation must not leave the ts claimed...
            assert ORIGINAL_TS not in adapter._processed_message_ts
            # ...so a user edit of the unanswered message still summons the bot.
            await adapter._handle_slack_message(edit, _body())

        asyncio.run(scenario())
        assert len(delivered) == 1

    def test_failure_does_not_release_a_preexisting_claim(self):
        """Sequential suppression survives a later failing duplicate."""
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        async def scenario():
            await adapter._handle_slack_message(_original_event(), _body())
            assert ORIGINAL_TS in adapter._processed_message_ts
            # A later invocation for the same ts that fails must not strip
            # the claim the successful turn already holds.
            adapter._resolve_user_name = AsyncMock(
                side_effect=RuntimeError("boom")
            )
            second = _original_event()
            second["client_msg_id"] = "cmid-replay"
            try:
                await adapter._handle_slack_message(second, _body())
            except RuntimeError:
                pass
            assert ORIGINAL_TS in adapter._processed_message_ts

        asyncio.run(scenario())
        assert len(delivered) == 1

    def test_failed_changed_message_releases_canonical_message_ts(self):
        delivered = []
        adapter = _make_adapter(delivered)
        calls = {"n": 0}

        async def _flaky_user_name_resolve(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("slack api died mid-enrichment")
            return "richard"

        adapter._resolve_user_name = _flaky_user_name_resolve

        edit1 = _unfurl_event()
        edit1["message"]["text"] = "<@U0BCLP7DB7B> edited once"
        edit1["message"]["edited"] = {"user": USER, "ts": "1787365412.000000"}
        edit2 = _unfurl_event()
        edit2["ts"] = "1787365413.000000"
        edit2["event_ts"] = "1787365413.000000"
        edit2["message"]["text"] = "<@U0BCLP7DB7B> edited twice"
        edit2["message"]["edited"] = {"user": USER, "ts": "1787365413.000000"}

        async def scenario():
            with pytest.raises(RuntimeError):
                await adapter._handle_slack_message(edit1, _body())
            assert ORIGINAL_TS not in adapter._processed_message_ts
            await adapter._handle_slack_message(edit2, _body())

        asyncio.run(scenario())
        assert len(delivered) == 1


class TestPreClaimRaceAndOutOfOrderDedup:
    def test_unfurl_during_cold_peer_bot_lookup_does_not_create_second_turn(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        dm_plain = {
            "type": "message",
            "user": USER,
            "text": "check https://example.com/store",
            "channel": "D0RACE12345",
            "channel_type": "im",
            "ts": ORIGINAL_TS,
            "team": TEAM,
            "client_msg_id": "cmid-dm-1",
        }
        dm_unfurl = {
            "type": "message",
            "subtype": "message_changed",
            "hidden": True,
            "channel": "D0RACE12345",
            "channel_type": "im",
            "team": TEAM,
            "ts": UNFURL_EVENT_TS,
            "event_ts": UNFURL_EVENT_TS,
            "message": {
                **dm_plain,
                "attachments": [{"title": "Example Store", "title_link": "https://example.com/store"}],
            },
            "previous_message": dict(dm_plain),
        }

        entered = asyncio.Event()
        release = asyncio.Event()
        calls = {"n": 0}

        async def _slow_is_bot(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                entered.set()
                await release.wait()
            return False

        adapter._resolve_user_is_bot = _slow_is_bot

        async def scenario():
            first = asyncio.create_task(adapter._handle_slack_message(dict(dm_plain), _body()))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            second = asyncio.create_task(adapter._handle_slack_message(dict(dm_unfurl), _body()))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not second.done()
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5.0)

        asyncio.run(scenario())
        assert len(delivered) == 1

    def test_genuine_edit_during_cold_peer_bot_lookup_does_not_create_second_turn(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        dm_plain = {
            "type": "message",
            "user": USER,
            "text": "check store 42",
            "channel": "D0RACE12346",
            "channel_type": "im",
            "ts": ORIGINAL_TS,
            "team": TEAM,
            "client_msg_id": "cmid-dm-edit-1",
        }
        dm_edit = {
            "type": "message",
            "subtype": "message_changed",
            "hidden": True,
            "channel": "D0RACE12346",
            "channel_type": "im",
            "team": TEAM,
            "ts": UNFURL_EVENT_TS,
            "event_ts": UNFURL_EVENT_TS,
            "message": {
                **dm_plain,
                "text": "check store 42 please",
                "edited": {"user": USER, "ts": "1787365411.000000"},
            },
            "previous_message": dict(dm_plain),
        }

        entered = asyncio.Event()
        release = asyncio.Event()
        calls = {"n": 0}

        async def _slow_is_bot(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                entered.set()
                await release.wait()
            return False

        adapter._resolve_user_is_bot = _slow_is_bot

        async def scenario():
            first = asyncio.create_task(adapter._handle_slack_message(dict(dm_plain), _body()))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            second = asyncio.create_task(adapter._handle_slack_message(dict(dm_edit), _body()))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not second.done()
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5.0)

        asyncio.run(scenario())
        assert len(delivered) == 1

    def test_edit_adding_mention_during_cold_lookup_on_ignored_message_still_delivers(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        unmentioned = {
            "type": "message",
            "user": USER,
            "text": "check https://example.com/store",
            "channel": CHANNEL,
            "channel_type": "channel",
            "ts": ORIGINAL_TS,
            "team": TEAM,
            "client_msg_id": "cmid-ign-1",
        }
        edited_with_mention = {
            "type": "message",
            "subtype": "message_changed",
            "hidden": True,
            "channel": CHANNEL,
            "channel_type": "channel",
            "team": TEAM,
            "ts": UNFURL_EVENT_TS,
            "event_ts": UNFURL_EVENT_TS,
            "message": {
                **unmentioned,
                "text": "<@U0BCLP7DB7B> check https://example.com/store",
                "edited": {"user": USER, "ts": "1787365411.000000"},
            },
            "previous_message": dict(unmentioned),
        }

        entered = asyncio.Event()
        release = asyncio.Event()
        calls = {"n": 0}

        async def _slow_is_bot(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                entered.set()
                await release.wait()
            return False

        adapter._resolve_user_is_bot = _slow_is_bot

        async def scenario():
            first = asyncio.create_task(adapter._handle_slack_message(dict(unmentioned), _body()))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            second = asyncio.create_task(adapter._handle_slack_message(dict(edited_with_mention), _body()))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not second.done()
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5.0)

        asyncio.run(scenario())
        assert len(delivered) == 1
        assert delivered[0].message_id == ORIGINAL_TS

    def test_out_of_order_changed_message_before_plain_message_produces_one_turn(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        edit = _unfurl_event()
        edit["message"]["text"] = "<@U0BCLP7DB7B> updated text"
        edit["message"]["edited"] = {"user": USER, "ts": "1787365411.000000"}

        async def scenario():
            await adapter._handle_slack_message(edit, _body())
            await adapter._handle_slack_message(_original_event(), _body())

        asyncio.run(scenario())
        assert len(delivered) == 1

    def test_non_edit_message_changed_with_previous_message_is_dropped(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        unfurl_with_prev = {**_unfurl_event(), "previous_message": _original_event()}
        old_edit = {"user": USER, "ts": "1787365410.500000"}
        stale_edit_ts = {
            "type": "message",
            "subtype": "message_changed",
            "hidden": True,
            "channel": CHANNEL,
            "channel_type": "channel",
            "team": TEAM,
            "ts": "1787365499.000100",
            "event_ts": "1787365499.000100",
            "message": {**_original_event(), "text": "<@U0BCLP7DB7B> formatted", "edited": old_edit},
            "previous_message": {**_original_event(), "text": "<@U0BCLP7DB7B> raw", "edited": old_edit},
        }

        async def scenario():
            await adapter._handle_slack_message(unfurl_with_prev, _body())
            await adapter._handle_slack_message(stale_edit_ts, _body())

        asyncio.run(scenario())
        assert len(delivered) == 0

    def test_outer_changed_without_team_shares_lock_with_plain_message(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        dm_plain = {
            "type": "message",
            "user": USER,
            "text": "check store 99",
            "channel": "D0RACE99999",
            "channel_type": "im",
            "ts": ORIGINAL_TS,
            "team": TEAM,
            "client_msg_id": "cmid-inner-team",
        }
        dm_edit_no_outer_team = {
            "type": "message",
            "subtype": "message_changed",
            "hidden": True,
            "channel": "D0RACE99999",
            "channel_type": "im",
            "ts": UNFURL_EVENT_TS,
            "event_ts": UNFURL_EVENT_TS,
            "message": {
                **dm_plain,
                "text": "check store 99 updated",
                "edited": {"user": USER, "ts": "1787365411.000000"},
            },
            "previous_message": dict(dm_plain),
        }

        entered = asyncio.Event()
        release = asyncio.Event()
        calls = {"n": 0}

        async def _slow_is_bot(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                entered.set()
                await release.wait()
            return False

        adapter._resolve_user_is_bot = _slow_is_bot

        async def scenario():
            first = asyncio.create_task(adapter._handle_slack_message(dict(dm_plain), None))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            second = asyncio.create_task(adapter._handle_slack_message(dict(dm_edit_no_outer_team), None))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not second.done()
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5.0)

        asyncio.run(scenario())
        assert len(delivered) == 1

    def test_cancelled_waiter_does_not_drop_claim_or_wedge_lock(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")

        dm_plain = {
            "type": "message",
            "user": USER,
            "text": "check store 77",
            "channel": "D0RACE77777",
            "channel_type": "im",
            "ts": ORIGINAL_TS,
            "team": TEAM,
            "client_msg_id": "cmid-cancel",
        }
        dm_edit = {
            "type": "message",
            "subtype": "message_changed",
            "hidden": True,
            "channel": "D0RACE77777",
            "channel_type": "im",
            "team": TEAM,
            "ts": UNFURL_EVENT_TS,
            "event_ts": UNFURL_EVENT_TS,
            "message": {
                **dm_plain,
                "text": "check store 77 updated",
                "edited": {"user": USER, "ts": "1787365411.000000"},
            },
            "previous_message": dict(dm_plain),
        }

        entered = asyncio.Event()
        release = asyncio.Event()
        calls = {"n": 0}

        async def _slow_is_bot(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                entered.set()
                await release.wait()
            return False

        adapter._resolve_user_is_bot = _slow_is_bot

        async def scenario():
            first = asyncio.create_task(adapter._handle_slack_message(dict(dm_plain), _body()))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            waiter = asyncio.create_task(adapter._handle_slack_message(dict(dm_edit), _body()))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            release.set()
            await asyncio.wait_for(first, timeout=5.0)
            later = dict(dm_edit, ts="1787365499.000200", event_ts="1787365499.000200")
            await asyncio.wait_for(adapter._handle_slack_message(later, _body()), timeout=5.0)

        asyncio.run(scenario())
        assert len(delivered) == 1
        assert ORIGINAL_TS in adapter._processed_message_ts

    def test_multi_workspace_claims_isolate_same_ts_while_blocking_same_team_replay(self):
        delivered = []
        adapter = _make_adapter(delivered)
        adapter._resolve_user_name = AsyncMock(return_value="richard")
        adapter._team_clients.update({"T_ONE": AsyncMock(), "T_TWO": AsyncMock()})

        plain = {
            "type": "message",
            "user": USER,
            "text": "hello",
            "channel": "D_SHARED",
            "channel_type": "im",
            "ts": ORIGINAL_TS,
            "client_msg_id": "cmid-mw",
        }
        edit_team_one = {
            "type": "message",
            "subtype": "message_changed",
            "hidden": True,
            "channel": "D_SHARED",
            "channel_type": "im",
            "ts": UNFURL_EVENT_TS,
            "event_ts": UNFURL_EVENT_TS,
            "message": {
                **plain,
                "text": "hello updated",
                "edited": {"user": USER, "ts": "1787365411.000000"},
            },
            "previous_message": dict(plain),
        }

        async def scenario():
            await adapter._handle_slack_message(dict(plain), {"team_id": "T_ONE"})
            await adapter._handle_slack_message(dict(edit_team_one), {"team_id": "T_ONE"})
            await adapter._handle_slack_message(dict(plain), {"team_id": "T_TWO"})

        asyncio.run(scenario())
        assert len(delivered) == 2
        assert {ev.source.scope_id for ev in delivered} == {"T_ONE", "T_TWO"}
