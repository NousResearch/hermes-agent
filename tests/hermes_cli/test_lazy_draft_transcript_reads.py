"""Lazy-draft transcript reads answer 200-empty instead of 404 (#135065).

A ``session.create`` for an empty draft intentionally has no DB row yet (anti
"Untitled" litter); the renderer's immediate ``/messages`` + ``/timeline`` reads
used to 404 and fail-latch the transcript bind on the client. These tests pin
the three-way contract at the REST boundary:

- a live in-memory draft            -> 200, empty transcript payloads
- a persisted session               -> normal DB-backed read, untouched
- a truly unknown session id        -> 404 preserved (only drafts divert)
"""
import contextlib
import httpx
import pytest
from fastapi import FastAPI

import tui_gateway.server as tui_server
from hermes_cli.web_routers.sessions import manage_router
from hermes_state import SessionDB
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with SessionDB(db_path=tmp_path / 'state.db'):
        pass
    application = FastAPI()
    application.include_router(manage_router)
    return application


@pytest.fixture
def live_draft():
    """Register a fake in-memory lazy draft in the gateway's session registry.

    Mirrors the record shape ``session.create`` mints: ``session_key`` plus the
    ``_db_row_pending`` stamp the registry helper filters on."""
    tui_server._sessions['draft-1'] = {'session_key': 'draft-1', '_db_row_pending': True}
    yield 'draft-1'
    tui_server._sessions.pop('draft-1', None)


@pytest.mark.asyncio
async def test_lazy_draft_messages_answer_200_empty(app, live_draft):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        r = await client.get(f'/api/sessions/{live_draft}/messages')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['messages'] == []
    assert body['session_id'] == live_draft
    assert body['pagination']['returned'] == 0


@pytest.mark.asyncio
async def test_lazy_draft_timeline_answers_200_empty(app, live_draft):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        r = await client.get(f'/api/sessions/{live_draft}/timeline')
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['entries'] == []
    assert body['pagination']['returned'] == 0
    assert body['pagination']['has_more'] is False


@pytest.mark.asyncio
async def test_persisted_session_messages_still_read_the_db(app, tmp_path):
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('persisted-1', source='cli')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            r = await client.get('/api/sessions/persisted-1/messages')
    assert r.status_code == 200, r.text
    assert r.json()['session_id'] == 'persisted-1'


@pytest.mark.asyncio
async def test_unknown_session_id_still_404s(app, tmp_path):
    # Production always serves against an initialized store; mirror that so the
    # assertion exercises route logic, not the uninitialized-store 503 guard.
    with SessionDB(db_path=tmp_path / 'state.db'):
        pass
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        r = await client.get('/api/sessions/never-existed/messages')
    assert r.status_code == 404, r.text


@pytest.fixture
def other_profile(app, monkeypatch, tmp_path):
    """A named profile ``other`` with its own home (and store dir), resolved by the router.

    Timestamp-based durable keys are only unique per profile (#100029), so a live draft
    and a persisted session CAN share one — these tests pin that the draft window stays
    inside its own profile."""
    home = tmp_path / 'profiles' / 'other'
    home.mkdir(parents=True)
    with SessionDB(db_path=home / 'state.db'):
        pass
    monkeypatch.setattr('hermes_cli.web_routers.sessions._cron_profile_home',
                        lambda name=None: (name or 'other', home))
    return home


def _register_live(key, profile_home=None):
    record = {'session_key': key, '_db_row_pending': True}
    if profile_home is not None:
        record['profile_home'] = profile_home
    tui_server._sessions[key] = record
    return key


@pytest.mark.asyncio
async def test_launch_draft_does_not_mask_other_profiles_persisted_session(app, other_profile, tmp_path):
    """The masking bug this scoping exists for: profile A's live draft must not 200-empty
    profile B's persisted session that carries the same durable key."""
    with SessionDB(db_path=other_profile / 'state.db') as db:
        db.create_session('shared-key', source='cli')
        db.append_message('shared-key', 'user', 'persisted body')
    _register_live('shared-key')  # launch-profile draft (records stamp no profile_home)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            r = await client.get('/api/sessions/shared-key/messages', params={'profile': 'other'})
    finally:
        tui_server._sessions.pop('shared-key', None)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['session_id'] == 'shared-key'
    assert body['pagination']['returned'] == 1
    assert body['messages'][0]['content'] == 'persisted body'


@pytest.mark.asyncio
async def test_named_profile_draft_answers_200_empty_for_its_own_profile(app, other_profile):
    _register_live('draft-other', profile_home=str(other_profile))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            r = await client.get('/api/sessions/draft-other/messages', params={'profile': 'other'})
    finally:
        tui_server._sessions.pop('draft-other', None)
    assert r.status_code == 200, r.text
    assert r.json()['pagination']['returned'] == 0


@pytest.mark.asyncio
async def test_named_profile_draft_does_not_leak_into_launch_scope(app, other_profile, tmp_path):
    # The launch store has no such row; the draft belongs to `other`, so the unscoped
    # request must fall through to the store and 404 — not 200-empty off another
    # profile's live session.
    with SessionDB(db_path=tmp_path / 'state.db'):
        pass
    _register_live('draft-other', profile_home=str(other_profile))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            r = await client.get('/api/sessions/draft-other/messages')
    finally:
        tui_server._sessions.pop('draft-other', None)
    assert r.status_code == 404, r.text


@pytest.mark.asyncio
async def test_lazy_draft_messages_payload_matches_empty_persisted_page(app, live_draft, tmp_path):
    """The empty-draft page must be the same page shape main serves for an empty persisted chat."""
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('empty-1', source='cli')
    cases = [
        {'limit': 10, 'offset': 5},   # explicit oldest page, offset echoed
        {},                            # default latest page (has_more/next_cursor/capabilities)
        {'order': 'latest'},           # explicit latest page
        {'limit': 25, 'order': 'latest'},
    ]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        for params in cases:
            draft = (await client.get(f'/api/sessions/{live_draft}/messages', params=params)).json()
            saved = (await client.get('/api/sessions/empty-1/messages', params=params)).json()
            draft.pop('session_id')
            saved.pop('session_id')
            assert draft == saved, params


@pytest.mark.asyncio
async def test_lifecycle_create_read_persist_read(app, monkeypatch, tmp_path):
    """Real standalone session.create: 200-empty before persistence, DB-backed reads after it.

    The record must carry the draft stamp on create and drop it when the row is written, so the
    REST shortcut opens and closes on the production path (not a hand-built flagged record).
    """
    db = storage_handle(tmp_path)
    monkeypatch.setattr(tui_server, '_get_db', lambda: db)
    monkeypatch.setattr(tui_server, '_resolve_model', lambda: 'test-model')
    monkeypatch.setattr(tui_server, '_start_agent_build', lambda *a, **k: None)
    resp = tui_server.handle_request({'id': '1', 'method': 'session.create',
                                      'params': {'cols': 80, 'source': 'desktop', 'cwd': str(tmp_path)}})
    sid = resp['result']['session_id']
    key = resp['result']['stored_session_id']
    record = tui_server._sessions[sid]
    try:
        assert record.get('_db_row_pending') is True
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            before_m = await client.get(f'/api/sessions/{key}/messages')
            before_t = await client.get(f'/api/sessions/{key}/timeline')
            assert before_m.status_code == 200, before_m.text
            assert before_m.json()['messages'] == []
            assert before_t.status_code == 200, before_t.text
            assert before_t.json()['entries'] == []

            assert tui_server._ensure_session_db_row(record) is True
            assert record.get('_db_row_pending') is None
            with SessionDB(db_path=tmp_path / 'state.db') as stored:
                stored.append_message(key, 'user', 'persisted body')
            after_m = await client.get(f'/api/sessions/{key}/messages')
            after_t = await client.get(f'/api/sessions/{key}/timeline')
        assert after_m.status_code == 200, after_m.text
        assert after_m.json()['messages'][0]['content'] == 'persisted body'
        assert after_t.status_code == 200, after_t.text
        assert after_t.json()['pagination']['total'] == 1
    finally:
        tui_server._sessions.pop(sid, None)


@pytest.mark.asyncio
async def test_seeded_branch_create_persists_and_clears_pending(app, monkeypatch, tmp_path):
    """A seeded branch child persists during session.create; its draft stamp must clear then."""
    db = storage_handle(tmp_path)
    monkeypatch.setattr(tui_server, '_get_db', lambda: db)
    monkeypatch.setattr(tui_server, '_resolve_model', lambda: 'test-model')
    monkeypatch.setattr(tui_server, '_start_agent_build', lambda *a, **k: None)
    with SessionDB(db_path=tmp_path / 'state.db') as stored:
        stored.create_session('parent-1', source='cli')
        stored.append_message('parent-1', 'user', 'parent body')
    resp = tui_server.handle_request({'id': '1', 'method': 'session.create',
                                      'params': {'cols': 80, 'source': 'desktop', 'cwd': str(tmp_path),
                                                 'parent_session_id': 'parent-1',
                                                 'messages': [{'role': 'user', 'content': 'hi'}]}})
    assert 'result' in resp, resp
    sid = resp['result']['session_id']
    key = resp['result']['stored_session_id']
    record = tui_server._sessions[sid]
    try:
        assert record.get('_db_row_pending') is None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            r = await client.get(f'/api/sessions/{key}/messages')
        assert r.status_code == 200, r.text
        assert r.json()['messages']
    finally:
        tui_server._sessions.pop(sid, None)


def _patch_seed_row_env(monkeypatch):
    from tui_gateway import server
    def fake_db(record):
        class _DB:
            pass
        return contextlib.nullcontext(_DB())
    def fake_persistence(db):
        class _Sessions:
            @staticmethod
            def get(key):
                return None
        class _P:
            sessions = _Sessions()
        return contextlib.nullcontext(_P())
    monkeypatch.setattr(server, '_ensure_session_db_row', lambda r: True)
    monkeypatch.setattr(server, '_persist_branch_seed', lambda r: (_ for _ in ()).throw(RuntimeError('seed failed')))
    monkeypatch.setattr(server, '_session_db', fake_db)
    monkeypatch.setattr(server, '_persistence_for', fake_persistence)
    return server


def test_seed_row_rearms_pending_after_confirmed_delete(monkeypatch):
    server = _patch_seed_row_env(monkeypatch)
    monkeypatch.setattr(server, '_discard_unadmitted', lambda persistence, key: ())
    record = {'session_key': 'seed-ok', 'cwd': '/tmp'}
    server._seed_row(record)
    assert record.get('_db_row_pending') is True


def test_seed_row_leaves_surviving_row_non_draft_when_cleanup_fails(monkeypatch):
    server = _patch_seed_row_env(monkeypatch)
    monkeypatch.setattr(server, '_discard_unadmitted',
                        lambda persistence, key: (_ for _ in ()).throw(RuntimeError('delete failed')))
    record = {'session_key': 'seed-fail', 'cwd': '/tmp'}
    server._seed_row(record)
    assert record.get('_db_row_pending') is None


def test_seed_row_leaves_pending_unset_when_persistence_unavailable(monkeypatch):
    server = _patch_seed_row_env(monkeypatch)
    monkeypatch.setattr(server, '_persistence_for', lambda db: contextlib.nullcontext(None))
    record = {'session_key': 'seed-nodb', 'cwd': '/tmp'}
    server._seed_row(record)
    assert record.get('_db_row_pending') is None


@pytest.mark.asyncio
async def test_lazy_draft_rejects_before_cursor_with_400(app, live_draft):
    """A well-formed cursor cannot address a rowless draft, matching a persisted session's 400."""
    from persistence.conversation.messages import TranscriptCursor, TranscriptView

    cursor = TranscriptCursor.for_lineage(
        position=1, durable_id=1, view=TranscriptView.DISPLAY, lineage_root='other-sess').encode()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        r = await client.get(f'/api/sessions/{live_draft}/messages',
                             params={'limit': 5, 'order': 'latest', 'include_compacted': True, 'before_cursor': cursor})
    assert r.status_code == 400, r.text


def test_seed_branch_row_clears_pending_when_row_survives(monkeypatch):
    from tui_gateway import server

    record = {'session_key': 'branch-1', 'cwd': '/tmp', '_db_row_pending': True}
    monkeypatch.setattr(server, '_persist_branch',
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError('copy failed')))

    class _Sessions:
        @staticmethod
        def get(key):
            return object()

    class _P:
        sessions = _Sessions()

    monkeypatch.setattr(server, '_session_db', lambda r: contextlib.nullcontext(object()))
    monkeypatch.setattr(server, '_persistence_for', lambda db: contextlib.nullcontext(_P()))
    server._seed_branch_row(record, 'branch-1', 'parent-1', [{'role': 'user', 'content': 'hi'}], 'desktop', None)
    assert record.get('_db_row_pending') is None


@pytest.mark.asyncio
async def test_lazy_draft_timeline_payload_matches_empty_persisted_page(app, live_draft, tmp_path):
    """The empty-draft timeline page must match the page main serves for an empty persisted chat."""
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('empty-tl', source='cli')
    params = {'limit': 7, 'after_row_id': 3}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        draft = (await client.get(f'/api/sessions/{live_draft}/timeline', params=params)).json()
        saved = (await client.get('/api/sessions/empty-tl/timeline', params=params)).json()
    draft.pop('session_id')
    saved.pop('session_id')
    assert draft == saved


@pytest.mark.asyncio
async def test_stale_pending_flag_does_not_hide_persisted_row(app, tmp_path):
    """A live record still flagged pending must not mask the durable row now in the store."""
    with SessionDB(db_path=tmp_path / 'state.db') as db:
        db.create_session('persist-2', source='cli')
        db.append_message('persist-2', 'user', 'durable body')
    _register_live('persist-2')
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            r = await client.get('/api/sessions/persist-2/messages')
    finally:
        tui_server._sessions.pop('persist-2', None)
    assert r.status_code == 200, r.text
    assert r.json()['messages'][0]['content'] == 'durable body'
