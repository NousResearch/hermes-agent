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
