"""The Inbox on the API server's REST surface.

Desktop and the Webapp read the Inbox over the gateway's JSON-RPC ``inbox.list``/``inbox.read``.
The API server's REST surface had no route for it, so a REST-only client could not list or mark
read cron runs filed with ``deliver: inbox``. These routes serve the same items and the same
shared ``last_read_at`` watermark through ``gateway/session_inbox.py``.
"""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from cron.inbox import INBOX_MARKER
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def session_db(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = session_db
    return adapter


def _create_inbox_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
    app.router.add_get("/api/inbox", adapter._handle_list_inbox)
    app.router.add_post("/api/inbox/{session_id}/read", adapter._handle_mark_inbox_read)
    return app


def _filed_run(session_db, session_id, *, job_name="standup", delivered_at=1.0, preview="Remember standup",
               unread=True, end_reason="cron_complete"):
    seed_session(session_db, session_id, "cron", title=job_name, end_reason=end_reason)
    session_db.sessions.patch_model_config(session_id, {INBOX_MARKER: {
        "job_id": "job-1", "job_name": job_name, "delivered_at": delivered_at, "preview": preview}})
    if unread:
        session_db.sessions.set_read(session_id, False)
    return session_id


def test_route_table_registers_inbox_routes(adapter):
    entries = [(method, path) for method, path, _ in adapter._http_route_table()]
    assert ("GET", "/api/inbox") in entries
    assert ("POST", "/api/inbox/{session_id}/read") in entries


@pytest.mark.asyncio
async def test_capabilities_advertises_inbox_endpoints(adapter):
    app = _create_inbox_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        data = await (await cli.get("/v1/capabilities")).json()
    assert data["endpoints"]["inbox"] == {"method": "GET", "path": "/api/inbox"}
    assert data["endpoints"]["inbox_read"] == {"method": "POST", "path": "/api/inbox/{session_id}/read"}


@pytest.mark.asyncio
async def test_list_inbox_returns_only_filed_runs_newest_first(adapter, session_db):
    _filed_run(session_db, "inbox-old", job_name="old", delivered_at=10.0)
    _filed_run(session_db, "inbox-new", job_name="new", delivered_at=20.0)
    _filed_run(session_db, "inbox-read", job_name="read", delivered_at=30.0, unread=False)
    seed_session(session_db, "plain-chat", "gui", title="An ordinary chat")
    app = _create_inbox_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/api/inbox")
        assert resp.status == 200
        data = await resp.json()
    assert [item["session_id"] for item in data["items"]] == ["inbox-read", "inbox-new", "inbox-old"]
    assert data["unread_count"] == 2
    newest = data["items"][1]
    assert newest == {
        "session_id": "inbox-new", "job_id": "job-1", "job_name": "new", "delivered_at": 20.0,
        "preview": "Remember standup", "unread": True, "running": False}


@pytest.mark.asyncio
async def test_list_inbox_limit_slices_the_page_not_the_badge(adapter, session_db):
    _filed_run(session_db, "inbox-a", delivered_at=1.0)
    _filed_run(session_db, "inbox-b", delivered_at=2.0)
    app = _create_inbox_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        data = await (await cli.get("/api/inbox?limit=1")).json()
    assert [item["session_id"] for item in data["items"]] == ["inbox-b"]
    assert data["unread_count"] == 2


@pytest.mark.asyncio
async def test_list_inbox_rejects_an_out_of_range_limit(adapter):
    app = _create_inbox_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        for raw in ("0", "201", "many"):
            resp = await cli.get(f"/api/inbox?limit={raw}")
            assert resp.status == 400, raw


@pytest.mark.asyncio
async def test_mark_inbox_read_and_unread_updates_the_shared_watermark(adapter, session_db):
    _filed_run(session_db, "inbox-item")
    app = _create_inbox_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/inbox/inbox-item/read", json={"read": True})
        assert resp.status == 200
        assert await resp.json() == {"session_id": "inbox-item", "unread": False}
        listed = await (await cli.get("/api/inbox")).json()
        assert listed["unread_count"] == 0

        resp = await cli.post("/api/inbox/inbox-item/read", json={"read": False})
        assert resp.status == 200
        assert await resp.json() == {"session_id": "inbox-item", "unread": True}
        listed = await (await cli.get("/api/inbox")).json()
        assert listed["unread_count"] == 1
    assert session_db.sessions.get("inbox-item").last_read_at == 0


@pytest.mark.asyncio
async def test_mark_read_defaults_to_read_and_refuses_bad_rows(adapter, session_db):
    _filed_run(session_db, "inbox-item")
    seed_session(session_db, "plain-chat", "gui", title="An ordinary chat")
    app = _create_inbox_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/inbox/inbox-item/read", json={})
        assert resp.status == 200
        assert (await resp.json())["unread"] is False

        missing = await cli.post("/api/inbox/nope/read", json={})
        assert missing.status == 404
        assert (await missing.json())["error"]["code"] == "inbox_item_not_found"

        not_inbox = await cli.post("/api/inbox/plain-chat/read", json={})
        assert not_inbox.status == 404

        bad = await cli.post("/api/inbox/inbox-item/read", json={"read": "yes"})
        assert bad.status == 400
        unknown = await cli.post("/api/inbox/inbox-item/read", json={"foo": 1})
        assert unknown.status == 400
