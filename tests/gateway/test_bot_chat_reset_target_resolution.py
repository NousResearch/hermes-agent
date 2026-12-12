"""Regression tests for #164425: Desktop Bot Chat and cron delivery after local /new reset.

When a canonical LOCAL Bot Chat undergoes ``/new`` or compression-exhaustion auto-reset
(``reset_local_target``), the logical owner row (``local-<hash>``) retains ``title='Bot Chat'``
and ``end_reason='session_reset'``, while live turns land in the reset child named by the
local creation receipt in ``state_meta``. Every server read and delivery discovery path must
follow that receipt (and any compression chain past it) instead of pinning Desktop or cron
deliveries to the dead pre-reset row.
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import pytest_asyncio

from gateway.config import GatewayConfig
from gateway.platforms.api_server_bot_chat import bot_chat_tip
from gateway.platforms.api_server_store import (
    read_session_messages_response,
    read_session_single_message_response,
)
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_controls import AuthorityConnection
from persistence.conversation.messages import NewMessage
from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId
from persistence_assembly import close_stores_under
from tests.fixtures.storage_holder import raw_holder


def _append(store, session_id: str, messages: list[dict]) -> list[int]:
    return [int(store.messages.append(SessionId(session_id), NewMessage.from_live(m))) for m in messages]


@pytest_asyncio.fixture
async def reset_bot_chat(tmp_path, monkeypatch):
    """A real SQLite store + SessionAuthority whose canonical Bot Chat has been reset via /new."""
    from gateway import run
    from gateway.session_bot import _target

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(
        run,
        "_load_gateway_config",
        lambda *_path: {"platform_toolsets": {"cli": []}, "model": {"default": "fixture"}},
    )
    session_store = SessionStore(home / "sessions", GatewayConfig())
    runner = SimpleNamespace(
        session_store=session_store,
        _session_db=session_store.persistence,
        adapters={},
        _draining=False,
        _evict_cached_agent=lambda route: None,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    from gateway.owner_identity import principal_subject

    subject = principal_subject({"user_id": "uid:1000", "provider": "local"})
    actor = SessionActor(
        subject,
        "default",
        frozenset({"session:create", "session:read", "session:submit", "session:control"}),
        "native",
    )
    ref, live, entry = await _target(authority, actor)
    store = authority.persistence
    owner = ref.session_id
    store.sessions.set_hidden(owner, True)
    old_ids = _append(
        store,
        owner,
        [
            {"role": "user", "content": "old november prompt", "timestamp": 1000.0},
            {"role": "assistant", "content": "old november dead-end reply", "timestamp": 1001.0},
        ],
    )
    child = "20261121_221919_live_reset"
    now = datetime(2026, 11, 21, 22, 19, 19, tzinfo=UTC)
    from gateway.session_local_recovery import reset_local_session

    reset_local_session(session_store, entry, child, now, None)
    new_ids = _append(
        store,
        child,
        [
            {"role": "user", "content": "fresh december question", "timestamp": 2000.0},
            {"role": "assistant", "content": "fresh december live reply", "timestamp": 2001.0},
        ],
    )
    try:
        yield SimpleNamespace(
            home=home,
            store=store,
            session_store=session_store,
            authority=authority,
            actor=actor,
            owner=owner,
            child=child,
            old_ids=old_ids,
            new_ids=new_ids,
            route=live.route,
        )
    finally:
        session_store.close_all_db_handles()
        close_stores_under(home)


def test_web_router_reads_live_reset_transcript_timeline_around_and_single_message(reset_bot_chat):
    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)
    with TestClient(app) as client:
        msgs = client.get(
            f"/api/sessions/{reset_bot_chat.owner}/messages?limit=120&order=latest&include_compacted=true"
        )
        assert msgs.status_code == 200, msgs.text
        body = msgs.json()
        assert body["session_id"] == reset_bot_chat.owner
        assert [m["content"] for m in body["messages"]] == [
            "fresh december question",
            "fresh december live reply",
        ]

        timeline = client.get(f"/api/sessions/{reset_bot_chat.owner}/timeline")
        assert timeline.status_code == 200, timeline.text
        tl = timeline.json()
        assert tl["session_id"] == reset_bot_chat.owner
        assert [e["preview"] for e in tl["entries"]] == ["fresh december question"]

        around = client.get(
            f"/api/sessions/{reset_bot_chat.owner}/messages/around?row_id={reset_bot_chat.new_ids[0]}"
        )
        assert around.status_code == 200, around.text
        ar = around.json()
        assert ar["session_id"] == reset_bot_chat.owner
        assert [m["content"] for m in ar["messages"]] == [
            "fresh december question",
            "fresh december live reply",
        ]

        single = client.get(
            f"/api/sessions/{reset_bot_chat.owner}/messages/{reset_bot_chat.new_ids[1]}"
        )
        assert single.status_code == 200, single.text
        sm = single.json()
        assert sm["session_id"] == reset_bot_chat.owner
        assert sm["message"]["content"] == "fresh december live reply"

        # A second reset leaves the intermediate reset segment directly readable without hijacking it.
        second = "20261125_080000_second_reset"
        current_entry = reset_bot_chat.session_store.lookup_by_session_key(reset_bot_chat.route)
        from gateway.session_local_recovery import reset_local_session

        reset_local_session(
            reset_bot_chat.session_store,
            current_entry,
            second,
            datetime(2026, 11, 25, 8, 0, 0, tzinfo=UTC),
            None,
        )
        _append(reset_bot_chat.store, second, [{"role": "user", "content": "second reset turn", "timestamp": 3000.0}])

        latest = client.get(f"/api/sessions/{reset_bot_chat.owner}/messages").json()
        assert latest["session_id"] == reset_bot_chat.owner
        assert [m["content"] for m in latest["messages"]] == ["second reset turn"]

        historical = client.get(f"/api/sessions/{reset_bot_chat.child}/messages").json()
        assert historical["session_id"] == reset_bot_chat.child
        assert [m["content"] for m in historical["messages"]] == [
            "fresh december question",
            "fresh december live reply",
        ]


@pytest.mark.asyncio
async def test_api_server_store_reads_live_reset_messages(reset_bot_chat):
    class _FakeAdapter:
        async def _get_existing_session_or_404(self, session_id):
            return reset_bot_chat.store.sessions.get(session_id), None

        async def _ensure_store_async(self):
            return reset_bot_chat.store

        def _store_beside(self, db):
            return db

        def _message_response(self, row):
            return row

    adapter = _FakeAdapter()
    list_req = SimpleNamespace(
        match_info={"session_id": reset_bot_chat.owner},
        query={"order": "latest", "limit": "50", "include_compacted": "true"},
    )
    list_res = await read_session_messages_response(
        adapter,
        list_req,
        coerce_bool=lambda val, default=False: str(val).lower() == "true" if val is not None else default,
        error_response=lambda msg, status, code="": {"error": msg, "status": status, "code": code},
        json_response=lambda payload: payload,
    )
    assert list_res["session_id"] == reset_bot_chat.child
    assert [m["content"] for m in list_res["data"]] == [
        "fresh december question",
        "fresh december live reply",
    ]

    single_req = SimpleNamespace(
        match_info={"session_id": reset_bot_chat.owner, "message_id": str(reset_bot_chat.new_ids[1])},
        query={},
    )
    single_res = await read_session_single_message_response(
        adapter,
        single_req,
        error_response=lambda msg, status, code="": {"error": msg, "status": status, "code": code},
        json_response=lambda payload: payload,
    )
    assert single_res["session_id"] == reset_bot_chat.child
    assert single_res["data"]["content"] == "fresh december live reply"


@pytest.mark.asyncio
async def test_profiles_roster_and_session_list_title_follow_local_reset(reset_bot_chat):
    from tui_gateway.server import _canonical_session_row

    # profiles.list (tui_gateway helper) reports the live post-reset segment.
    canonical = _canonical_session_row(reset_bot_chat.store, reset_bot_chat.home)
    assert canonical is not None
    assert canonical["id"] == reset_bot_chat.owner
    assert canonical["resolved_id"] == reset_bot_chat.child
    assert canonical["root_title"] == "Bot Chat"
    assert canonical["preview"] == "fresh december live reply"
    assert canonical["message_count"] == 2
    assert canonical["live_message_count"] == 2

    # profiles.list (persistence roster_sessions) agrees on SQLite.
    roster = reset_bot_chat.store.sessions.roster_sessions(owner_user_id=reset_bot_chat.actor.subject, owner=None)
    assert roster.canonical_session is not None
    assert roster.canonical_session.id == reset_bot_chat.owner
    assert roster.canonical_session.resolved_id == reset_bot_chat.child
    assert roster.canonical_session.preview == "fresh december live reply"
    assert roster.canonical_session.message_count == 2

    # session.list { title: "Bot Chat" } reports logical owner + live resolved segment metadata.
    conn = AuthorityConnection(
        reset_bot_chat.authority,
        SimpleNamespace(write=lambda frame: None),
        {"user_id": "uid:1000", "provider": "local", "profile_id": "default", "instance_id": "fixture"},
    )
    try:
        listed = await conn.list_sessions(None, {"title": "Bot Chat", "include_hidden": True, "limit": 50})
        assert len(listed["sessions"]) == 1
        row = listed["sessions"][0]
        assert row["session_id"] == reset_bot_chat.owner
        assert row["id"] == reset_bot_chat.owner
        assert row["resolved_id"] == reset_bot_chat.child
        assert row["root_title"] == "Bot Chat"
        assert row["message_count"] == 2
    finally:
        await conn.close()

    # tui_gateway session.list { title: "Bot Chat" } agrees on the resolved post-reset target.
    from tui_gateway.server import _session_list_by_title

    tui_listed = _session_list_by_title("req-1", reset_bot_chat.store, "Bot Chat")
    assert len(tui_listed["result"]["sessions"]) == 1
    assert tui_listed["result"]["sessions"][0]["resolved_id"] == reset_bot_chat.child

    # Accidental archive of a reset Bot Chat whose live child ended ws_orphan_reap still resurrects.
    reset_bot_chat.store.sessions.end(SessionId(reset_bot_chat.child), "ws_orphan_reap")
    raw_holder(reset_bot_chat.store)._execute_write(
        lambda c: c.execute("UPDATE sessions SET archived = 1 WHERE id = ?", (reset_bot_chat.owner,))
    )
    assert reset_bot_chat.store.sessions.get_by_title("Bot Chat") is not None
    resurrected = _canonical_session_row(reset_bot_chat.store, reset_bot_chat.home)
    assert resurrected is not None
    assert resurrected["resolved_id"] == reset_bot_chat.child
    assert reset_bot_chat.store.sessions.get(SessionId(reset_bot_chat.owner)).archived is False
    assert reset_bot_chat.store.sessions.get(SessionId(reset_bot_chat.child)).end_reason is None

    # A deliberately archived reset Bot Chat whose live child ended non-recoverably releases the title.
    reset_bot_chat.store.sessions.end(SessionId(reset_bot_chat.child), "user_exit")
    raw_holder(reset_bot_chat.store)._execute_write(
        lambda c: c.execute("UPDATE sessions SET archived = 1, auto_archived = 0 WHERE id = ?", (reset_bot_chat.owner,))
    )
    assert reset_bot_chat.store.sessions.get_by_title("Bot Chat") is None
    assert reset_bot_chat.store.sessions.unarchive_recoverable(SessionId(reset_bot_chat.owner)) is False


@pytest.mark.asyncio
async def test_bot_delivery_discovery_and_admission_succeed_after_reset(reset_bot_chat, monkeypatch):
    from bots.live_delivery import _bot_chat_tip
    from gateway import session_bot

    assert _bot_chat_tip(reset_bot_chat.home) == reset_bot_chat.child

    # api_server_bot_chat.bot_chat_tip recognizes both the logical owner and the live reset child.
    owner_tip = bot_chat_tip(reset_bot_chat.authority, reset_bot_chat.owner)
    child_tip = bot_chat_tip(reset_bot_chat.authority, reset_bot_chat.child)
    assert owner_tip is not None and owner_tip["id"] == reset_bot_chat.child
    assert child_tip is not None and child_tip["id"] == reset_bot_chat.child

    admitted: list[str] = []

    async def fake_admit(authority, actor, home, root, key, message, ref, live, entry, **_kw):
        admitted.append(entry.session_id)
        return {"status": "queued", "delivery_id": key, "session_id": ref.session_id, "message": message}

    monkeypatch.setattr(session_bot, "_admit", fake_admit)
    connection = SimpleNamespace(authority=reset_bot_chat.authority, actor=reset_bot_chat.actor)

    # Pinning the discovered live target succeeds (normal cron delivery after /new).
    res_live = await session_bot._deliver(
        connection,
        {"id": "a" * 32, "profile": "default", "message": "cron report 1", "session_id": reset_bot_chat.child},
    )
    assert res_live["status"] == "queued"

    # Pinning the logical owner across a concurrent /new race also succeeds without admission_conflict.
    res_owner = await session_bot._deliver(
        connection,
        {"id": "b" * 32, "profile": "default", "message": "cron report 2", "session_id": reset_bot_chat.owner},
    )
    assert res_owner["status"] == "queued"
    assert admitted == [reset_bot_chat.child, reset_bot_chat.child]

    # Pinning an unrelated session still fails closed with admission_conflict.
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        await session_bot._deliver(
            connection,
            {"id": "c" * 32, "profile": "default", "message": "wrong target", "session_id": "unrelated-session"},
        )


def test_untracked_compression_after_reset_resolves_to_deepest_tip(reset_bot_chat):
    """If a post-reset segment compresses past the receipt, reads and delivery still reach the tip."""
    from bots.live_delivery import _bot_chat_tip
    from hermes_cli.web_routers.sessions import manage_router
    from tui_gateway.server import _canonical_session_row

    comp_tip = "20261126_090000_comp_tip"
    store = reset_bot_chat.store
    store.sessions.end(SessionId(reset_bot_chat.child), "compression")
    raw_holder(store)._execute_write(
        lambda conn: conn.execute(
            "INSERT INTO sessions(id, source, user_id, session_key, chat_id, parent_session_id, started_at) "
            "VALUES (?, 'local', ?, ?, ?, ?, 4000.0)",
            (comp_tip, reset_bot_chat.actor.subject, reset_bot_chat.route, reset_bot_chat.owner, reset_bot_chat.child),
        )
    )
    _append(store, comp_tip, [{"role": "assistant", "content": "post-compression reply", "timestamp": 4001.0}])

    assert _bot_chat_tip(reset_bot_chat.home) == comp_tip
    canonical = _canonical_session_row(store, reset_bot_chat.home)
    assert canonical is not None and canonical["resolved_id"] == comp_tip
    assert canonical["preview"] == "post-compression reply"

    app = FastAPI()
    app.include_router(manage_router)
    with TestClient(app) as client:
        msgs = client.get(f"/api/sessions/{reset_bot_chat.owner}/messages").json()
        assert msgs["session_id"] == reset_bot_chat.owner
        assert msgs["messages"][-1]["content"] == "post-compression reply"


def test_ws_resume_of_reset_bot_chat_follows_local_receipt_to_live_segment(reset_bot_chat):
    """session.resume on the logical owner rebinds to the live post-reset segment, not the dead root."""
    from tui_gateway import server

    ctx = server._Resume("req-resume", {}, reset_bot_chat.owner)
    ctx.persistence = reset_bot_chat.store
    ctx.found = {"id": reset_bot_chat.owner, "title": "Bot Chat"}

    server._resume_follow_tip(ctx)

    assert ctx.target == reset_bot_chat.child
    assert ctx.found["id"] == reset_bot_chat.child
