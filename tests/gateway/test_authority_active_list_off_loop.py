"""``session.active_list`` takes no contested lock and makes no store read on the gateway's loop.

Desktop polls this verb every 45 s (``session-states.ts`` ``onEventSilence``). A running turn's status
took the session's stream lock, the approval gate's lock and the viewer-request lock on the loop
thread; the turn's own thread holds each while it publishes or asks, so the shared loop (every
client's heartbeats and streamed tokens) waited behind it. A history mount's authorization read its
import binding from the store on the loop too.

Each case below stalls one of those on another thread and requires the loop to keep running while the
listing waits: the stall's own thread releases it only after a timeout, so a listing that waits on the
loop thread is seen as that timeout having passed.
"""
import asyncio
import json
import threading

import pytest

from tests.gateway.test_authority_active_list import owner as listing_owner
from tests.waiting import async_wait_until

listing = listing_owner  # the active-list fixture, under a name the gateway conftest's `owner` does not shadow

STALL_S = 5.0


class _Stall:
    """Holds the code under test at one point on whichever thread reaches it, until ``release()`` or
    ``STALL_S``; ``on_loop`` records whether the loop thread was the one held."""

    def __init__(self):
        self.reached, self.released, self.timed_out = threading.Event(), threading.Event(), threading.Event()
        self.on_loop = False
        self.loop_thread = threading.get_ident()

    def hold(self):
        self.on_loop |= threading.get_ident() == self.loop_thread
        self.reached.set()
        if not self.released.wait(STALL_S):
            self.timed_out.set()

    def release(self):
        self.released.set()


class _HeldLock:
    """``lock`` held by a helper thread; the listing's attempt to take it is the stall point."""

    def __init__(self, lock, stall):
        self._lock, self._stall = lock, stall
        self._held = threading.Event()
        threading.Thread(target=self._holder, daemon=True).start()
        assert self._held.wait(2.0)

    def _holder(self):
        with self._lock:
            self._held.set()
            self._stall.released.wait(STALL_S)

    def __enter__(self):
        self._stall.hold()
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._lock, name)


async def _listing_waits_off_the_loop(listing, stall, read):
    task = asyncio.create_task(read())
    try:
        # Polled on the loop: it cannot run while the loop thread itself is the one held.
        await async_wait_until(stall.reached.is_set, timeout=STALL_S * 2, what='the listing reached the stall')
        loop_ran_while_held = not stall.timed_out.is_set()
        stall.release()
        result = await asyncio.wait_for(task, STALL_S * 2)
    finally:
        stall.release()
        task.cancel()
    assert not stall.on_loop and loop_ran_while_held, 'the listing held the gateway loop while it waited'
    return result


def _stream_lock(monkeypatch, live, stall):
    monkeypatch.setattr(live.event_stream, 'lock', _HeldLock(live.event_stream.lock, stall))


def _approval_lock(monkeypatch, live, stall):
    from approval import gate
    # A prompt still pending on the controls: the status read asks the gate whether it is live.
    live.controls.pending['prompt-1'] = ('route-1', {'kind': 'approval', 'prompt_id': 'prompt-1', 'execution_generation': 0})
    monkeypatch.setattr(gate, '_lock', _HeldLock(gate._lock, stall))


def _viewer_request_lock(monkeypatch, live, stall):
    from gateway import session_server_requests
    monkeypatch.setattr(session_server_requests, '_lock', _HeldLock(session_server_requests._lock, stall))


@pytest.mark.asyncio
@pytest.mark.parametrize('hold', [_stream_lock, _approval_lock, _viewer_request_lock],
                         ids=['stream', 'approval-gate', 'viewer-requests'])
async def test_a_running_turns_held_lock_does_not_stall_the_loop(listing, monkeypatch, hold):
    await listing.submit('hi')
    stall = _Stall()
    hold(monkeypatch, listing.authority.sessions['chat'], stall)
    rows = await _listing_waits_off_the_loop(listing, stall, listing.active)
    assert rows['chat']['status'] == 'working'


@pytest.mark.asyncio
async def test_the_status_read_never_settles_a_successor_turns_prompt(listing, monkeypatch):
    """The listing's generation can be a turn behind by the time the status worker reads it: the poll
    reports the open question and leaves it to the viewer, never pruning it or publishing it settled."""
    from types import SimpleNamespace
    await listing.submit('hi')
    live = listing.authority.sessions['chat']
    published = []
    monkeypatch.setattr(live.event_stream, 'publish', lambda *args, **kwargs: published.append(kwargs))
    prompt = {'kind': 'clarify', 'prompt_id': 'ask-1', 'execution_generation': 10**6}  # a successor turn's
    live.controls.pending['ask-1'] = (SimpleNamespace(event=threading.Event()), prompt)
    rows = await listing.active()
    assert rows['chat']['status'] == 'waiting'
    assert 'ask-1' in live.controls.pending and published == []


def _mount(listing, sid, subject, *, install=True):
    """Seed an imported row whose binding names *subject*; the read-only mount, installed unless asked not to."""
    from gateway.session_authority import LiveSession
    from gateway.session_history_mount import _ROUTE_PREFIX
    from gateway.session_persistence import authority_persistence
    from persistence.sqlite.authority._binding_history import BINDING_PREFIX
    from tests.fixtures.storage_seed import seed_session
    store = authority_persistence(listing.authority)
    seed_session(store, sid, 'webui')
    store.state_meta.set(BINDING_PREFIX + sid, json.dumps(['live', subject]))
    mount = LiveSession(None, _ROUTE_PREFIX + sid)
    if install:
        listing.authority.sessions[sid] = mount
    return mount


def _viewer(listing):
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(listing.authority, object(), {'user_id': 'viewer'}).actor


@pytest.mark.asyncio
@pytest.mark.parametrize('read', ['live_listing_facts', 'history_bindings'])
async def test_a_stalled_store_read_does_not_stall_the_loop(listing, monkeypatch, read):
    from gateway.session_live_listing import live_entries
    from gateway.session_persistence import authority_persistence

    actor = _viewer(listing)
    _mount(listing, 'imported', actor.subject)
    store = authority_persistence(listing.authority)
    repository = type(store.sessions if read == 'live_listing_facts' else store.bindings)
    stall, original = _Stall(), getattr(repository, read)

    def stalled(self, *args, **kwargs):
        stall.hold()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(repository, read, stalled)
    entries = await _listing_waits_off_the_loop(listing, stall, lambda: live_entries(listing.authority, actor))
    # The mount was authorized by the binding the hop read: it names this viewer.
    assert {entry.session_id for entry in entries} == {'chat', 'imported'}


@pytest.mark.asyncio
async def test_a_session_mounted_during_the_binding_read_is_read_in_a_later_hop(listing, monkeypatch):
    """Each hop reads every mount in the batch at once, and a session the batch already holds that is
    replaced by a mount while it ran is read by the next hop: never by ``authorize`` on the loop."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_live_listing import live_entries
    from gateway.session_persistence import authority_persistence

    actor = _viewer(listing)
    _mount(listing, 'imported', actor.subject)
    _mount(listing, 'imported-2', actor.subject)
    late = _mount(listing, 'late', actor.subject, install=False)
    listing.authority.sessions['late'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='late'), 'late')
    repository = type(authority_persistence(listing.authority).bindings)
    bulk, single = repository.history_bindings, repository.history_binding
    loop_thread, hops, loop_reads = threading.get_ident(), [], []

    def reading(self, session_ids):
        hops.append(sorted(session_ids))
        listing.authority.sessions['late'] = late  # replaced by a mount while the first hop runs
        return bulk(self, session_ids)

    def single_read(self, session_id):
        if threading.get_ident() == loop_thread:
            loop_reads.append(session_id)
        return single(self, session_id)

    monkeypatch.setattr(repository, 'history_bindings', reading)
    monkeypatch.setattr(repository, 'history_binding', single_read)
    entries = await live_entries(listing.authority, actor)
    assert hops == [['imported', 'imported-2'], ['late']] and loop_reads == []
    assert {entry.session_id for entry in entries} == {'chat', 'imported', 'imported-2', 'late'}


@pytest.mark.asyncio
async def test_a_session_restored_anew_during_the_read_is_masked_off_the_loop(listing, monkeypatch):
    """Retired and restored while the batch read runs: the new entry's stream (its lock held by a turn's
    thread) is masked in a worker too."""
    from gateway import session_live_listing
    from gateway.session_authority import LiveSession
    old, stall = listing.authority.sessions['chat'], _Stall()
    real = session_live_listing._store_facts

    def restore_anew(store, session_ids, **kwargs):
        renewed = LiveSession(old.source, old.route)
        monkeypatch.setattr(renewed.event_stream, 'lock', _HeldLock(renewed.event_stream.lock, stall))
        listing.authority.sessions['chat'] = renewed
        return real(store, session_ids, **kwargs)

    monkeypatch.setattr(session_live_listing, '_store_facts', restore_anew)
    rows = await _listing_waits_off_the_loop(listing, stall, listing.active)
    assert rows['chat']['status'] == 'idle'
    assert listing.authority.sessions['chat'] is not old


@pytest.mark.asyncio
async def test_a_retired_authority_with_a_mount_still_refuses(listing):
    """The binding hop is skipped for a retired authority, so ``authorize`` refuses the listing as before."""
    from gateway.session_live_listing import live_entries
    from persistence.core.errors import AuthorityRefusal
    actor = _viewer(listing)
    _mount(listing, 'imported', actor.subject)
    listing.authority.retired = True
    try:
        with pytest.raises(AuthorityRefusal) as refused:
            await live_entries(listing.authority, actor)
        assert refused.value.reason == 'runtime_retired'
    finally:
        listing.authority.retired = False


@pytest.mark.asyncio
async def test_a_session_retired_during_the_status_read_is_not_listed(listing, monkeypatch):
    from gateway import session_active_list
    real = session_active_list._statuses

    def retired_mid_read(entries):
        listing.authority.sessions.pop('chat')
        return real(entries)

    monkeypatch.setattr(session_active_list, '_statuses', retired_mid_read)
    assert await listing.active() == {}


@pytest.mark.asyncio
async def test_a_profile_parked_during_the_status_read_lists_nothing(listing, monkeypatch):
    from gateway import session_active_list
    await listing.submit('hi')
    real = session_active_list._statuses

    def parked_mid_read(entries):
        listing.authority.retiring = True
        return real(entries)

    monkeypatch.setattr(session_active_list, '_statuses', parked_mid_read)
    try:
        assert await listing.active() == {}
    finally:
        listing.authority.retiring = False
