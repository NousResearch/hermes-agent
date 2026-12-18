"""``session.create`` stages its new session off the owner loop (GW-93, #147665).

Staging is one synchronous read chain: the profile's ``config.yaml`` and ``.env``, the launch policy
built from them, the exact-retry row and the launch key. Three lines below, the creation commit
already runs in ``tracked_write``'s worker thread (N50); the staging read was left on the loop. When
the shared read pool has no pooled reader left, ``StoreHolder._read_ctx`` serves the read from the
writer connection under the holder's mutex (``persistence/sqlite/_holder.py::_read_ctx_gen``), so a
starved pool parks the loop on that mutex for every read staging makes. An unanswered liveness probe
then makes the watchdog kill every running turn.

Real: SessionStore/SessionAuthority/AuthorityConnection, a real ``config.yaml`` and store.
Seam: a SimpleNamespace runner; the writer mutex is held by a plain thread, as in
``tests/gateway/test_owner_loop_writes_bot_chat_create.py``.
"""
import asyncio
import threading
import time

import pytest

from tests.fixtures.storage_holder import raw_holder
from tests.gateway.test_follow_profile_followups import _profile
from tests.gateway.test_session_follow_profile_config import _owner

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home


@pytest.fixture
def home():
    from gateway import run
    from hermes_constants import get_hermes_home
    profile = get_hermes_home()
    profile.mkdir(parents=True, exist_ok=True)
    _profile(profile, 'fixture-model', 1, 'fixture-key')
    return profile


def _params(home, request_id, **extra):
    return dict(request_id=request_id, source='gui', cwd=str(home), toolsets=[], **extra)


@pytest.mark.asyncio
async def test_a_starved_read_pool_does_not_park_the_loop_under_session_create(home, monkeypatch):
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    holder = raw_holder(authority.persistence)
    # Every pooled read permit is out: a read is served from the writer connection under the mutex.
    monkeypatch.setattr(holder, '_checkout_read_conn', lambda: None)
    release = threading.Event()

    def hold_writer():
        with holder._lock:
            release.wait(2.5)  # the reader stage waits here instead of the pool it has no permit for

    writer = threading.Thread(target=hold_writer, daemon=True)
    writer.start()
    gaps = []

    async def ticker():  # an idle viewer's work on the same loop: this is what the watchdog probes
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.02)  # health: allow HX013 -- the ticker's period is the stall measurement
            now = time.monotonic()
            gaps.append(now - last)
            last = now
    tick = asyncio.create_task(ticker())
    await asyncio.sleep(0.05)  # health: allow HX013 -- the ticker takes its baseline before the create
    try:
        response = await asyncio.wait_for(owner.dispatch(
            {'id': 'create', 'method': 'session.create', 'params': _params(home, 'starved')}), 60)
    finally:
        release.set()
        await asyncio.to_thread(writer.join, 10)
        tick.cancel()
        await owner.close()
        store.close_all_db_handles()
    assert 'result' in response, response
    assert gaps, 'the ticker never ran'
    assert max(gaps) < 1.0, f'session.create parked the owner loop {max(gaps):.2f}s behind a starved read pool'


@pytest.mark.asyncio
async def test_session_create_stages_and_resolves_its_title_off_the_loop(home, monkeypatch):
    from gateway import session_local, session_local_title
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    loop_thread = threading.get_ident()
    seen = {'resolve_titled_session': [], 'stage_local_session': []}
    real_resolve, real_stage = session_local_title.resolve_titled_session, session_local.stage_local_session

    def resolve(*args, **kwargs):
        seen['resolve_titled_session'].append(threading.get_ident())
        return real_resolve(*args, **kwargs)

    def stage(*args, **kwargs):
        seen['stage_local_session'].append(threading.get_ident())
        return real_stage(*args, **kwargs)

    monkeypatch.setattr(session_local_title, 'resolve_titled_session', resolve)
    monkeypatch.setattr(session_local, 'stage_local_session', stage)
    try:
        response = await owner.dispatch(
            {'id': 'create', 'method': 'session.create', 'params': _params(home, 'titled', title='Off loop')})
    finally:
        await owner.close()
        store.close_all_db_handles()
    assert 'result' in response, response
    sid = response['result']['session_id']
    for name, idents in seen.items():
        assert idents, f'{name} was not called by session.create'
        assert loop_thread not in idents, f'{name} ran on the event loop thread'
    # Only the reads moved: the session is still created, published and registered on the owner.
    assert sid in authority.sessions
    assert authority.persistence.sessions.get(sid) is not None


def _cold(authority, sid):
    """Retire the session from memory the way the gateway does (``session_retirement.retire_idle``):
    the row and its receipt stay, so the next open is a cold restore."""
    live = authority.sessions.pop(sid)
    authority.launch_sources.pop(sid, None)
    authority.retired_routes[sid] = live.route
    authority.retired_local.add(sid)


def _watch(monkeypatch, events, *targets):
    """Record ``(what, thread)`` for every call to ``module.name``, in call order."""
    for module, name in targets:
        real = getattr(module, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            events.append((_name, threading.get_ident()))
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)


@pytest.mark.asyncio
async def test_a_cold_exact_retry_publishes_on_the_loop_after_the_worker_reads_it(home, monkeypatch):
    """Desktop's ``prepareCreate`` reuses a create's ``request_id`` until it has a result
    (``canonical-protocol.ts``), so this retry is reachable. Its session can be out of memory (dropped
    by ``retire_idle``, or an ended row boot left for the first touch): the retry then publishes, which
    writes the authority's memory and the route, and that stays one step on the owner loop."""
    from gateway import session_local_recovery
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        first = await owner.dispatch({'id': 'create', 'method': 'session.create', 'params': _params(home, 'retry')})
        assert 'result' in first, first
        sid = first['result']['session_id']
        _cold(authority, sid)
        assert sid not in authority.sessions
        loop_thread = threading.get_ident()
        events = []
        _watch(monkeypatch, events, (session_local_recovery, 'publish_local_session'))
        retry = await owner.dispatch({'id': 'retry', 'method': 'session.create', 'params': _params(home, 'retry')})
    finally:
        await owner.close()
        store.close_all_db_handles()
    assert 'result' in retry, retry
    assert retry['result']['session_id'] == sid
    published = [thread for name, thread in events if name == 'publish_local_session']
    assert published, ('the retry never published the session it found', events)
    assert all(thread == loop_thread for thread in published), ('a retry published on a worker', loop_thread, published)
    assert sid in authority.sessions


@pytest.mark.asyncio
async def test_an_exact_retry_commits_its_compression_catch_up_in_a_worker(home, monkeypatch):
    """A receipt an older build compacted past its tip has a catch-up due, which is a write. The retry
    commits it in a tracked worker and publishes on the loop; run from the staging worker it would
    adopt inline, outside ``tracked_write``, and publish there too."""
    from gateway import session_local_adoption, session_local_recovery
    from persistence_assembly import open_persistence
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    scope = authority.persistence.scope
    try:
        first = await owner.dispatch({'id': 'create', 'method': 'session.create', 'params': _params(home, 'retry')})
        assert 'result' in first, first
        sid = first['result']['session_id']
        await owner.close()
        store.close_all_db_handles()
        with open_persistence(scope) as classic:
            _compact_like_0_22_2(classic, sid, 'compressed-child')
        # A cold owner of the same store: the row exists, nothing is in memory, the catch-up is due.
        store, runner, authority, owner = _owner(home)
        runner._peek_session_state = lambda key: None
        loop_thread = threading.get_ident()
        events = []
        _watch(monkeypatch, events, (session_local_recovery, 'publish_local_session'), (session_local_adoption, '_adopt'))
        retry = await owner.dispatch({'id': 'retry', 'method': 'session.create', 'params': _params(home, 'retry')})
        lineage = list(authority.persistence.bindings.receipt(sid).lineage)
    finally:
        await owner.close()
        store.close_all_db_handles()
    assert 'result' in retry, retry
    assert retry['result']['session_id'] == sid
    assert 'compressed-child' in lineage, ('the catch-up never committed', lineage)
    adopted = [thread for name, thread in events if name == '_adopt']
    published = [thread for name, thread in events if name == 'publish_local_session']
    assert adopted and loop_thread not in adopted, ('the catch-up ran on the event loop', loop_thread, events)
    assert published and published[0] == loop_thread, ('the retry published off the loop', loop_thread, events)
    assert sid in authority.sessions
