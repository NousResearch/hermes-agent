"""A cron job that posts into a thread that already exists, named in ``deliver`` or the one the job was
created in: does the reply there see the message, and is the thread's conversation left as it was? Real
``SessionStore`` and ``state.db``; only the send is faked."""

import asyncio
from concurrent.futures import Future
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cron.scheduler_delivery import _deliver_result
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore

BRIEF = "the tiler offers Tuesday"
TS, DISCORD_THREAD = "1700000000.000100", "223456789012345678"
# What each adapter puts on a reply inside the thread.
REPLIES = {
    "telegram": dict(chat_id="-1001234567", chat_type="group", user_id="4242", thread_id="77"),
    "telegram-dm": dict(chat_id="4242", chat_type="dm", user_id="4242", thread_id="88"),
    "slack": dict(chat_id="C0BBBB2222", chat_type="group", user_id="U1", thread_id=TS, scope_id="T0BBBB222"),
    "discord": dict(chat_id=DISCORD_THREAD, chat_type="thread", user_id="7", thread_id=DISCORD_THREAD),
    "mattermost": dict(chat_id="chan", chat_type="channel", user_id="u", thread_id="root72"),
    "google_chat": dict(chat_id="spaces/A", chat_type="group", user_id="a@x.io", thread_id="spaces/A/threads/T"),
    "matrix": dict(chat_id="!room:x.org", chat_type="dm", user_id="@a:x.org", thread_id="$ev"),
}
# Mattermost and Google Chat threads cannot be named in ``deliver``; only a job made there posts into one.
NAMED = {
    "telegram": "telegram:-1001234567:77", "telegram-dm": "telegram:4242:88", "slack": f"slack:C0BBBB2222:{TS}",
    "discord": f"discord:123456789012345678:{DISCORD_THREAD}", "matrix": "matrix:!room:x.org:$ev",
}
WAYS = [(name, "named") for name in NAMED] + [(name, "origin") for name in REPLIES]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    return SessionStore(tmp_path / "home" / "sessions", GatewayConfig())


def _source(name):
    return SessionSource(platform=Platform(name.partition("-")[0]), **REPLIES[name])


def _say(store, source, text):
    entry = store.get_or_create_session(source)
    store.append_to_transcript(entry.session_id, {"role": "user", "content": text})
    return entry


def _deliver(store, name, way="named", *, origin=None, scope="T0BBBB222", job_config=None):
    platform = _source(name).platform
    adapter = AsyncMock()
    adapter._session_store = store
    adapter.scope_id_for_chat = MagicMock(return_value=scope)
    adapter.send.return_value = MagicMock(success=True, message_id="m1", raw_response=None)
    config = job_config or GatewayConfig()
    config.platforms = {platform: MagicMock(enabled=True, extra={})}
    loop = MagicMock()
    loop.is_running.return_value = True

    def run(coro, _loop):
        future = Future()
        future.set_result(asyncio.run(coro))
        return future

    job = {"id": "j1", "name": "kitchen", "deliver": "origin" if way == "origin" else NAMED[name], "attach_to_session": True}
    if origin := origin or (REPLIES[name] if way == "origin" else None):
        job["origin"] = {"platform": platform.value, **origin}
    with patch("gateway.config.load_gateway_config", return_value=config), \
         patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
         patch("asyncio.run_coroutine_threadsafe", side_effect=run):
        assert _deliver_result(job, BRIEF, adapters={platform: adapter}, loop=loop) is None
    adapter.create_handoff_thread.assert_not_awaited()


def _reply_sees_brief(store, source):
    entry = store.get_or_create_session(source)
    return any(BRIEF in str(m.get("content")) for m in store.load_transcript(entry.session_id))


@pytest.mark.parametrize("state", ["new", "existing", "idle", "stopped"])
@pytest.mark.parametrize("name, way", WAYS)
def test_reply_sees_the_brief_and_the_conversation_is_left_alone(store, name, way, state):
    """The append-only mirror is the floor in every cell. A stopped conversation stays stopped until the user writes
    again, and that message starts a fresh one, as without the job."""
    source = _source(name)
    if state != "new":
        entry = _say(store, source, "hello")
        if state == "idle":
            entry.updated_at -= timedelta(days=10)
        if state == "stopped":
            assert store.suspend_session(entry.session_key)
        before = (entry.session_id, entry.updated_at, entry.suspended, entry.origin.user_id)

    _deliver(store, name, way)

    if state != "new":
        (entry,) = store.list_sessions()  # no second conversation beside the reply's
        assert (entry.session_id, entry.updated_at, entry.suspended, entry.origin.user_id) == before
        if state == "idle":
            assert store.list_sessions(active_minutes=5) == []
    # Only where the reply's key is known. A Matrix room id does not say whether it is a DM; the origin does.
    seeded = name in {"telegram", "telegram-dm", "slack", "discord"} or (name, way) == ("matrix", "origin")
    if state == "new":
        assert len(store.list_sessions()) == seeded  # never an orphan row
    assert _reply_sees_brief(store, source) is (seeded if state == "new" else state != "stopped")


@pytest.mark.parametrize("origin, seeded", [
    (dict(chat_id="!room:x.org", chat_type="dm"), True),
    (dict(chat_id="!room:x.org"), False),             # type unknown
    (dict(chat_id="!other:x.org", chat_type="dm"), False),  # says nothing about this room
])
def test_matrix_room_is_seeded_only_when_its_origin_names_the_type(store, origin, seeded):
    _deliver(store, "matrix", origin=origin)
    assert len(store.list_sessions()) == seeded
    assert _reply_sees_brief(store, _source("matrix")) is seeded


@pytest.mark.parametrize("scope, seeded", [("T0BBBB222", True), (None, False)])
@pytest.mark.parametrize("state", ["new", "existing"])
def test_slack_workspace_is_the_targets_or_left_to_the_mirror(store, scope, seeded, state):
    """The job was made in workspace A; the thread is in workspace B, or in one nobody can name yet."""
    source = _source("slack")
    if state == "existing":
        _say(store, source, "hello")
    _deliver(store, "slack", scope=scope, origin=dict(chat_id="C0AAAA111", scope_id="T0AAAA111", chat_type="group"))
    assert len(store.list_sessions()) == (seeded or state == "existing")
    assert _reply_sees_brief(store, source) is (seeded or state == "existing")


@pytest.mark.parametrize("launch, profile", [(True, False), (False, True)])
def test_per_user_threads_follow_the_session_stores_setting(store, launch, profile):
    """One gateway, two profiles that disagree: the store keys the reply by the launch profile's value."""
    store.config.thread_sessions_per_user = launch
    source = _source("telegram")
    _deliver(store, "telegram", origin=dict(chat_id="-1001234567", chat_type="group", user_id="4242"),
             job_config=GatewayConfig(thread_sessions_per_user=profile))
    (entry,) = store.list_sessions()
    assert entry.session_key == store._generate_session_key(source)
    assert _reply_sees_brief(store, source)


def test_a_group_job_leaves_a_stopped_slack_dm_alone():
    """``in_channel`` seeds a flat session and would replace the DM's stopped one; the plain mirror does not."""
    from cron.scheduler_delivery_origin import flat_dm_seedable
    assert not flat_dm_seedable({"platform": "slack", "chat_id": "C1", "chat_type": "group"}, "D1")
    assert flat_dm_seedable({}, "D1") and flat_dm_seedable({"chat_type": "dm"}, "D1")
