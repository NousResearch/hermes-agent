"""The live listings walk every live session; their store reads must not run on the gateway's loop.

A gateway can hold thousands of live session rows (a restart refills the registry from receipts);
``session.list`` / ``session.active_list`` walked them one at a time on the loop thread, with three
full hydrations and a receipt JSON parse per session and no suspension point. Measured on a
4,049-row store the loop stalled past 10 s, the Telegram adapter's ``updater.stop()`` missed its
deadline and the adapter was declared fatal (#141236).

Pinned here: the loop gets a turn while a listing is in flight, no store read of the walk runs on the
loop thread, the reads are batched (not one per session), and the closed-and-unviewed rule is kept.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.session_persistence import authority_persistence
from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.fixtures.storage_seed import seed_session

SESSION_COUNT = 300  # more than one LISTING_BATCH


@pytest_asyncio.fixture
async def owner(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    from gateway.session_authority import LiveSession, initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=None, _adapter_for_source=lambda source: None)
    authority = await initialize_session_authority(runner, profile_id='live', instance_id='owner')
    sids = []
    for index in range(SESSION_COUNT):
        sid = f'sess-{index:03d}'
        seed_session(store.persistence, sid, 'telegram')
        authority.sessions[sid] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id=sid), sid)
        sids.append(sid)
    connection = AuthorityConnection(authority, object(), {'user_id': 'viewer'})

    async def listing(method, **params):
        reply = await connection.dispatch({'id': 1, 'method': method, 'params': params})
        assert 'result' in reply, reply
        return reply['result']['sessions']

    yield SimpleNamespace(authority=authority, db=store.persistence, sids=sids, listing=listing)


def _count_reads_by_thread(monkeypatch, *stores):
    """Every read connection checkout the walk makes on the storage interface's holders, keyed by whether it
    ran on the loop thread."""
    loop_thread = threading.get_ident()
    reads = {'loop': 0, 'worker': 0}
    for store in stores:
        def counting(self, *args, _original=type(store)._read_ctx, **kwargs):
            reads['loop' if threading.get_ident() == loop_thread else 'worker'] += 1
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(type(store), '_read_ctx', counting)
    return reads


@pytest.mark.asyncio
@pytest.mark.parametrize('method, params', [('session.list', {}), ('session.list', {'picker': True}),
                                            ('session.active_list', {})])
async def test_a_live_listing_reads_the_store_off_the_loop_in_batches(owner, monkeypatch, method, params):
    reads = _count_reads_by_thread(monkeypatch, raw_holder(authority_persistence(owner.authority)))
    rows = await owner.listing(method, **params)
    assert len(rows) == (200 if method == 'session.list' else SESSION_COUNT)
    assert reads['loop'] == 0, reads
    # One worker read per batch, never one per session.
    assert 0 < reads['worker'] < SESSION_COUNT // 10, reads


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['session.list', 'session.active_list'])
async def test_a_live_listing_gives_the_loop_a_turn_before_it_returns(owner, method):
    order = []

    async def sweep():
        await owner.listing(method)
        order.append('listing')

    async def competing():
        order.append('competing')

    # Scheduled in this order, so an unyielding sweep appends first.
    await asyncio.gather(sweep(), competing())
    assert order == ['competing', 'listing'], order


@pytest.mark.asyncio
async def test_a_closed_unviewed_local_session_still_leaves_the_live_feed(owner):
    """The batched read keeps ``closed_and_unviewed``: a local session whose receipt target is ended
    and that nobody views is listed as resumable (stored feed), not live; an open one stays live."""
    import json
    closed, open_ = owner.sids[0], owner.sids[1]
    seed_session(owner.db, 'target-closed', 'tui', end_reason='tui_close')
    seed_session(owner.db, 'target-open', 'tui')
    for sid, target in ((closed, 'target-closed'), (open_, 'target-open')):
        owner.db.state_meta.set(policy_key(sid), json.dumps({'entry': {'session_id': target}}))
    owner.db.state_meta.set(policy_key(owner.sids[2]), '{not json')
    # newest, so session.list's 200-row window holds all three
    raw_holder(owner.db)._execute_write(lambda conn: conn.execute(
        'UPDATE sessions SET started_at = 9e9 WHERE id IN (?,?,?)', owner.sids[:3]))
    for method in ('session.list', 'session.active_list'):
        ids = {row['id'] for row in await owner.listing(method)}
        assert closed not in ids and open_ in ids and owner.sids[2] in ids, method


@pytest.mark.asyncio
async def test_a_session_retired_during_the_read_is_not_listed_or_restored(owner, monkeypatch):
    from gateway import session_live_listing
    original = session_live_listing._store_facts
    gone = owner.sids[5]

    def retire_midway(db, ids, **kwargs):
        owner.authority.sessions.pop(gone, None)
        return original(db, ids, **kwargs)

    monkeypatch.setattr(session_live_listing, '_store_facts', retire_midway)
    ids = {row['id'] for row in await owner.listing('session.active_list')}
    assert gone not in ids and gone not in owner.authority.sessions


@pytest.mark.asyncio
async def test_a_profile_parked_during_the_off_loop_read_lists_nothing(owner, monkeypatch):
    """The store read is an await: a park (unserve) can retire the authority while it runs, and the
    batch read for it belongs to the home's next owner, not to this listing."""
    from gateway import session_live_listing
    real = session_live_listing._store_facts

    def parked_mid_read(db, batch, **kwargs):
        owner.authority.retiring = True
        return real(db, batch, **kwargs)

    monkeypatch.setattr(session_live_listing, '_store_facts', parked_mid_read)
    actor = SimpleNamespace(profile_id='live', subject='viewer', capabilities=frozenset({'session:read'}))
    monkeypatch.setattr(owner.authority, 'authorize', lambda *a: None)
    assert await session_live_listing.live_entries(owner.authority, actor) == []


@pytest.mark.asyncio
async def test_closed_history_is_rejected_before_picker_row_hydration(owner, monkeypatch):
    """A large ended receipt backlog cannot pay Python projection costs on either live feed."""
    import json

    from gateway.session_live_listing import live_entries
    from gateway.session_contract import SessionActor

    active, watched, held, running, unknown, queued, *closed = owner.sids
    for sid in (watched, held, running, unknown, queued):
        seed_session(owner.db, 'target-' + sid, 'local', end_reason='tui_close')
    rows = [(policy_key(sid), json.dumps({'entry': {'session_id': 'target-' + sid}}))
            for sid in (watched, held, running, unknown, queued, *closed)]

    def close_history(conn):
        conn.executemany('INSERT INTO sessions(id, source, started_at, ended_at) VALUES (?, ?, ?, ?)',
                         [('target-' + sid, 'cron', 1, 2) for sid in closed])
        conn.executemany('INSERT INTO state_meta(key, value) VALUES (?, ?)', rows)
        conn.execute('UPDATE sessions SET source = ? WHERE id = ?', ('cron', held))

    # Establish real ledger states before adding the deliberately minimal picker receipts.
    for sid in (running, unknown, queued):
        owner.db.admissions.admit(epoch=owner.authority.epoch, principal_id='viewer', session_id=sid,
                                  request_id=f'input-{sid}', payload={'text': 'synthetic'})
        if sid != queued:
            claim = owner.db.admissions.claim(epoch=owner.authority.epoch, session_id=sid)
            assert claim is not None
            if sid == running:
                running_start = claim.started_at
                assert running_start is not None
            if sid == unknown:
                assert owner.db.admissions.mark_unknown(epoch=owner.authority.epoch,
                    admission_id=claim.admission_id, generation=claim.generation) == 'unknown'
    raw_holder(owner.db)._execute_write(close_history)
    owner.authority.sessions[watched].subscribers['viewer'] = object()
    owner.authority.sessions[held].settling['claim'] = {
        'admission_id': 'claim', 'status': 'started', 'seq': 1, 'started_at': 123.0,
    }
    actor = SessionActor('viewer', 'live', frozenset({'session:read'}), 'test')

    # Count construction in the SQLite adapter, not just rows surviving a Python filter.
    from persistence.sqlite.conversation import sessions as sqlite_sessions
    original = sqlite_sessions.LiveListingRow
    materialized = []

    def count(*args, **kwargs):
        row = original(*args, **kwargs)
        materialized.append(row.id)
        return row

    monkeypatch.setattr(sqlite_sessions, 'LiveListingRow', count)
    visible = {active, watched, held, running, unknown}
    entries = await live_entries(owner.authority, actor)
    assert {entry.session_id for entry in entries if not entry.closed} == visible
    assert {entry.session_id: entry.handle.execution_state for entry in entries}[unknown] == 'unknown'
    assert len(materialized) == len(visible)
    assert set(materialized) == visible
    assert set(owner.authority.sessions) == set(owner.sids)  # no lifecycle or DB mutation
    assert owner.db.sessions.get('target-' + closed[-1]).ended_at == 2
    for method in ('session.list', 'session.active_list'):
        materialized.clear()
        response = {row['id']: row for row in await owner.listing(method)}
        assert set(response) == visible
        assert len(materialized) == len(visible)
        assert set(materialized) == visible
        if method == 'session.active_list':
            assert response[held]['turn_started_at'] == 123.0
            assert response[running]['turn_started_at'] == running_start
        for sid in (held, running):
            assert response[sid].get('running') is True or response[sid].get('status') == 'working'


@pytest.mark.asyncio
@pytest.mark.parametrize('override', ['viewer', 'settling', 'viewer_during_remask'])
async def test_closed_row_which_gains_override_during_store_read_is_listed(owner, monkeypatch, override):
    import json

    sid = owner.sids[0]
    seed_session(owner.db, 'target-ended', 'local', end_reason='tui_close')
    owner.db.state_meta.set(policy_key(sid), json.dumps({'entry': {'session_id': 'target-ended'}}))
    original = type(owner.db.sessions).live_listing_facts
    loop = asyncio.get_running_loop()

    def gain_override():
        live = owner.authority.sessions[sid]
        if override != 'settling':
            live.subscribers['viewer'] = True
        else:
            with live.event_stream.lock:
                live.settling['claim'] = {
                    'admission_id': 'claim', 'status': 'started', 'seq': 1, 'started_at': 123.0,
                }

    def on_loop(change):
        """Worker thread: apply *change* on the loop and return only once it has landed inside the hop."""
        landed = threading.Event()
        loop.call_soon_threadsafe(lambda: (change(), landed.set()))
        assert landed.wait(30)

    if override == 'viewer_during_remask':
        from gateway import session_live_listing
        from gateway.session_authority import LiveSession
        old = owner.authority.sessions[sid]
        renewed = LiveSession(old.source, old.route)
        masks = session_live_listing._masks

        def attach_during_remask(lives, pending, shown):
            if lives.get(sid) is renewed and len(lives) == 1:
                on_loop(gain_override)
            return masks(lives, pending, shown)

        monkeypatch.setattr(session_live_listing, '_masks', attach_during_remask)

    seen = []

    def attach_after_read(self, session_ids, **kwargs):
        facts = original(self, session_ids, **kwargs)
        if sid in session_ids:
            seen.append(sid in facts.rows)
            if len(seen) == 1:
                if override == 'viewer_during_remask':
                    on_loop(lambda: owner.authority.sessions.__setitem__(sid, renewed))
                else:
                    on_loop(gain_override)
        return facts

    monkeypatch.setattr(type(owner.db.sessions), 'live_listing_facts', attach_after_read)
    rows = {row['id']: row for row in await owner.listing('session.active_list')}
    assert sid in rows
    assert seen == [False, True]  # omitted, then re-read once without the filter
    if override == 'settling':
        assert rows[sid]['turn_started_at'] == 123.0
