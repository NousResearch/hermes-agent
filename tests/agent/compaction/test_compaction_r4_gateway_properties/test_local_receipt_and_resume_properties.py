"""Zero-mock properties: a local receipt's compression catch-up, and ``session.resume`` by a segment.

Every example runs in its own ``TemporaryDirectory`` holding a fresh ``HERMES_HOME`` whose real
``config.yaml`` names the profile model and empty ``cli`` toolsets. The gateway is a real
``GatewayRunner`` shell (its constructor's config-driven init steps, no platform connects) over a
real ``SessionStore`` and its SQLite ``state.db``; the authority is a real ``SessionAuthority`` (booted
by ``initialize_session_authority``, or built unrecovered like an owner whose boot never reached the
session); every request goes through a real ``AuthorityConnection``.

Properties:

* **Catch-up oracle** (#140060). A local session is compacted by a 0.22.2-style writer (the tip ends
  ``compression``, children copy the route columns, no receipt change) into a chain of ``n`` children,
  ``n`` in ``[1, chain_cap() + 2]``. The chain is adopted iff every child carries the route, the chain
  does not loop back into the lineage, and the receipt's origin is this owner's (or lacks its
  ``profile``). Adopted: receipt ``lineage == [owner, *children]``, ``entry.session_id == tip``, the
  session is published and resumes on the tip's transcript. Otherwise the stored receipt is
  byte-identical and the session is refused ``storage_unavailable``. Checked on three paths: a cold
  boot, a socket ``session.resume`` on an unrecovered owner, and a synchronous restore on the owner
  loop, which always refuses that read, hands the write to a tracked worker (observed with a sqlite
  trace callback on the store's writer connection: no ``state_meta`` write on the loop thread), and
  publishes the session once the worker commits.
* Multiplexed secondary profile: a receipt whose origin lost its ``profile`` still catches up on boot
  and keeps its own entry, changed only in its target.
* The TUI's short resume hint (``local-`` + 16 hex) opens the session it abbreviates.
* **Resume by segment** (LC-12, #139306): over a chain of ``k`` real compression publishes, resuming any
  segment (warm or cold authority) opens the logical owner with the retained history for its owner and
  is ``permission_denied`` for another principal; a fork that copied the owner's ``chat_id`` is refused
  ``storage_unavailable``.
* Reset segments of a ``local``/``bot_room``/``cron`` chat (#148581): resume and every read path by the
  segment id answer for the owner and read the post-reset transcript.
* An unadopted compression tip: reads by the owner id resolve, and resume by the owner id opens after at
  most one ``storage_unavailable`` while the catch-up commits off the loop.
* Pre-authority ``cli``/``tui``/``gui`` rows: resume by any segment of a legacy compression chain is
  handed to ``resolve_local_target`` on the lineage tip and opens the adopted tip.

Stand-ins: none for production objects or methods. ``_compact_like_0_22_2`` writes the rows an older
release wrote through the raw SQLite holder (no storage verb writes an untracked compression). The
owner-loop observation installs ``sqlite3.Connection.set_trace_callback`` on the holder's real writer
connection (a sqlite hook that records, it replaces nothing). The multiplexed test reuses
``tests.gateway.test_session_authorities_multiplex._reserve_homes``, which points the stdlib
``Path.home`` at the test directory so profile discovery stays inside it. Each example's loop is bounded
(``_drive``). A catch-up that never commits keeps boot recovery re-preparing forever by design ("never
give up"), uncancellable from here: that mutant fails by the runner's file timeout, as the legacy test did.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from gateway.session import SessionStore
from gateway.session_controls import AuthorityConnection
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import close_stores_under, open_persistence_reader, store_location
from tests.fixtures.storage_holder import chain_cap, policy_key, raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session

_CONFIG = {'platform_toolsets': {'cli': []}, 'model': {'default': 'frozen', 'context_length': 128000}}
_CAPS = ['session:create', 'session:read', 'session:control']
def _slow(examples):
    return settings(deadline=None, max_examples=examples, phases=[Phase.explicit, Phase.reuse, Phase.generate])
_LABELS = ('local', 'bot_room', 'cron', 'cli', 'tui', 'gui')


@contextlib.contextmanager
def _home():
    """A fresh HERMES_HOME with its real config.yaml; every store under it is closed on exit."""
    with tempfile.TemporaryDirectory(prefix='r4w1-', ignore_cleanup_errors=True) as tmp:
        home = Path(tmp) / 'home'
        home.mkdir()
        (home / 'config.yaml').write_text(json.dumps(_CONFIG), encoding='utf-8')
        saved = os.environ.get('HERMES_HOME')
        os.environ['HERMES_HOME'] = str(home)
        token = set_hermes_home_override(home)
        try:
            yield home
        finally:
            close_stores_under(home)
            reset_hermes_home_override(token)
            if saved is None:
                os.environ.pop('HERMES_HOME', None)
            else:
                os.environ['HERMES_HOME'] = saved


def _drive(coro, budget=90.0):
    """One example's event loop, bounded, so a settle that never finishes fails the example."""
    asyncio.run(asyncio.wait_for(coro, budget))


def _runner(home):
    config = GatewayConfig()
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.session_store = SessionStore(home / 'sessions', config)
    runner.config = config
    runner.adapters = {}
    runner._init_runtime_settings()
    runner._init_lifecycle_state()
    runner._init_runtime_caches()
    runner._init_registries_and_clocks()
    runner._init_session_db()
    return runner


async def _boot(home, instance_id):
    from gateway.session_authority import initialize_session_authority
    return await initialize_session_authority(_runner(home), profile_id=str(home), instance_id=instance_id)


def _unrecovered(home, instance_id):
    """An owner of the store whose boot recovery never reached the session: its first read restores."""
    from gateway.session_authority import SessionAuthority
    runner = _runner(home)
    db = runner.session_store.persistence
    return SessionAuthority(runner, profile_id=str(home), instance_id=instance_id, persistence=db,
                            epoch=db.runtime.begin_epoch(instance_id=instance_id))


def _connect(authority, user_id='owner'):
    return AuthorityConnection(authority, object(), {
        'provider': 'local', 'user_id': user_id, 'profile_id': authority.profile_id,
        'instance_id': authority.instance_id, 'capabilities': list(_CAPS)})


async def _call(authority, method, sid, user_id='owner'):
    connection = _connect(authority, user_id)
    try:
        return await connection.dispatch({'id': 1, 'method': method, 'params': {'session_id': sid}})
    finally:
        await connection.close()


async def _settle(authority):
    from gateway.session_runtime_workers import mutation_tasks
    while tasks := mutation_tasks(authority):
        await asyncio.gather(*tasks)


def _create(authority, home, *, source='tui', request_id='r'):
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    actor = SessionActor('owner', authority.profile_id, frozenset({'session:create', 'session:read'}), 'socket')
    return create_local_session(authority, actor, {'request_id': request_id, 'source': source,
                                                   'cwd': str(home), 'model': 'frozen', 'toolsets': []}).session_id


def _raw_receipt(db, sid):
    return db.state_meta.get(policy_key(sid))


def _write_receipt(db, sid, receipt):
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        'UPDATE state_meta SET value=? WHERE key=?', (json.dumps(receipt), policy_key(sid))))


def _compact_like_0_22_2(db, owner, children, *, unrouted=(), label='tui', loop=False):
    """0.22.2's compaction of a session it resumed by id, as one transaction: every step ends
    ``compression`` and its child copies the parent's route columns (none for an index in
    ``unrouted``). No receipt, routing entry or epoch is touched. ``loop``: the tip also ends
    ``compression`` and the owner names it as its parent, so the walk leads back into the lineage."""
    def write(conn):
        parent = conn.execute('SELECT * FROM sessions WHERE id=?', (owner,)).fetchone()
        route = (parent['user_id'], parent['session_key'], parent['chat_id'], parent['chat_type'],
                 parent['origin_json'])
        for index, (step, child) in enumerate(zip([owner, *children], children)):
            conn.execute("UPDATE sessions SET ended_at=?, end_reason='compression' WHERE id=?", (time.time(), step))
            conn.execute('''INSERT INTO sessions(id,source,model,parent_session_id,cwd,profile_name,
                user_id,session_key,chat_id,chat_type,origin_json,started_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''',
                (child, label, parent['model'], step, parent['cwd'], parent['profile_name'],
                 *((None,) * 5 if index in unrouted else route), time.time()))
        if loop:
            conn.execute("UPDATE sessions SET end_reason='compression' WHERE id=?", (children[-1],))
            conn.execute('UPDATE sessions SET parent_session_id=? WHERE id=?', (children[-1], owner))
    raw_holder(db)._execute_write(write)
    seed_messages(db, children[-1], {'role': 'user', 'content': f'after compression into {children[-1]}'})


@contextlib.contextmanager
def _writer_threads(db):
    """Thread idents of every ``state_meta`` write statement on the store's writer connection."""
    holder = raw_holder(db)
    holder._execute_write(lambda conn: None)
    conn, seen = holder._conn, []
    conn.set_trace_callback(lambda sql: seen.append(threading.get_ident())
                            if 'state_meta' in sql and not sql.lstrip().upper().startswith('SELECT') else None)
    try:
        yield seen
    finally:
        conn.set_trace_callback(None)


# --- the 0.22.2 catch-up oracle ---------------------------------------------------------------

_CAP = chain_cap()
# Chains past one walk cost a thousand rows each: pinned below, and drawn rarely.
_lengths = st.sampled_from([1, 2, 3, 4, 1, 2, 3, 4, _CAP, _CAP + 2])


@st.composite
def _catch_ups(draw):
    n = draw(_lengths)
    unrouted = draw(st.one_of(st.just(()), st.sampled_from(sorted({0, n // 2, n - 1})).map(lambda i: (i,))))
    return dict(n=n, unrouted=unrouted, origin=draw(st.sampled_from(['own', 'foreign', 'missing'])),
                loop=draw(st.booleans()), label=draw(st.sampled_from(_LABELS)),
                path=draw(st.sampled_from(['boot', 'socket', 'loop'])))


def _cell(n, path, unrouted=(), origin='own', loop=False, label='tui'):
    return dict(n=n, unrouted=unrouted, origin=origin, loop=loop, label=label, path=path)


@_slow(8)
@given(case=_catch_ups())
@example(case=_cell(2, 'boot'))                          # resumes on its compressed tip
@example(case=_cell(1, 'boot', unrouted=(0,)))           # an unrouted child is not adopted
@example(case=_cell(1, 'boot', origin='foreign'))        # a foreign origin stays refused
@example(case=_cell(_CAP + 1, 'boot'))                   # longer than one walk: adopted whole
@example(case=_cell(_CAP + 1, 'boot', loop=True))        # loops back past one walk: never adopted
@example(case=_cell(_CAP + 2, 'socket'))
@example(case=_cell(_CAP, 'loop', unrouted=(_CAP - 1,)))
@example(case=_cell(1, 'loop'))                          # a restore on the owner loop hands it to a worker
@example(case=_cell(1, 'socket', label='bot_room'))
def test_an_untracked_compression_is_adopted_exactly_when_the_model_says(case):
    n = case['n']
    children = [f'classic-child-{i}' for i in range(n)]
    adopted = not case['unrouted'] and not case['loop'] and case['origin'] != 'foreign'
    with _home() as home:
        async def run():
            first = await _boot(home, 'first')
            owner = _create(first, home)
            seed_messages(first.persistence, owner, {'role': 'user', 'content': 'before the downgrade'})
            close_stores_under(home)
            db = _runner(home).session_store.persistence
            _compact_like_0_22_2(db, owner, children, unrouted=case['unrouted'], label=case['label'],
                                 loop=case['loop'])
            if case['origin'] != 'own':
                receipt = json.loads(_raw_receipt(db, owner))
                if case['origin'] == 'foreign':
                    receipt['entry']['origin']['profile'] = 'other-profile'
                else:  # a single-profile receipt may already omit it
                    receipt['entry']['origin'].pop('profile', None)
                _write_receipt(db, owner, receipt)
            before = _raw_receipt(db, owner)
            close_stores_under(home)
            if case['path'] == 'boot':
                authority = await _boot(home, 'second')
                assert (owner in authority.sessions) is adopted
                reply = await _call(authority, 'session.resume', owner)
            elif case['path'] == 'socket':
                authority = _unrecovered(home, 'second')
                reply = await _call(authority, 'session.resume', owner)
                if adopted:
                    if 'error' in reply:
                        assert reply['error']['message'] == 'storage_unavailable', reply
                        await _settle(authority)
                        reply = await _call(authority, 'session.resume', owner)
                else:
                    await _settle(authority)
            else:
                from gateway.session_local_recovery import restore_local_session
                authority = _unrecovered(home, 'second')
                with _writer_threads(authority.persistence) as writes:
                    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
                        restore_local_session(authority, owner)
                    assert _raw_receipt(authority.persistence, owner) == before, 'the catch-up ran inline'
                    await _settle(authority)
                assert threading.get_ident() not in writes, 'the catch-up wrote on the owner loop'
                assert bool(writes) is adopted
                assert (owner in authority.sessions) is adopted, 'the committed catch-up was not published'
                reply = await _call(authority, 'session.resume', owner)
            db = authority.persistence
            if adopted:
                receipt = json.loads(_raw_receipt(db, owner))
                assert receipt['lineage'] == [owner, *children]
                assert receipt['entry']['session_id'] == children[-1]
                assert 'error' not in reply, reply
                assert reply['result']['messages'][-1]['content'] == f'after compression into {children[-1]}'
            else:
                assert _raw_receipt(db, owner) == before
                assert owner not in authority.sessions
                # Never the owner on its refused receipt (a native owner may still adopt an unrouted
                # legacy-labelled tip as its own pre-authority conversation).
                assert reply.get('result', {}).get('session_id') != owner, reply
                from gateway.session_local_recovery import restore_local_session
                with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
                    await asyncio.to_thread(restore_local_session, authority, owner)
        _drive(run())


@pytest.mark.asyncio
async def test_a_compacted_secondary_receipt_missing_its_origin_profile_restores(tmp_path, monkeypatch):
    """LC-18's one tolerance (an origin without ``profile``) composes with the catch-up on a served secondary."""
    from gateway.run import _profile_runtime_scope
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner as multiplex_runner

    root, homes = _reserve_homes(tmp_path, monkeypatch, names=('alpha',))
    for _, profile_home in homes:
        (profile_home / 'config.yaml').write_text(json.dumps(_CONFIG), encoding='utf-8')
    process_ownership.reserve([h for _, h in homes])
    runners = []
    try:
        first = multiplex_runner(root, homes)
        runners.append(first)
        await initialize_gateway_runtime(first)
        home = homes[1][1]
        authority = first.session_authorities.for_home(home)
        actor = SessionActor('owner', authority.profile_id,
                             frozenset({'session:create', 'session:read', 'session:control'}), 'socket')
        with _profile_runtime_scope(home, {}):
            sid = create_local_session(authority, actor, {'request_id': 'old-desktop', 'source': 'gui',
                                                          'cwd': str(tmp_path), 'model': 'frozen',
                                                          'toolsets': []}).session_id
        receipt = json.loads(_raw_receipt(authority.persistence, sid))
        receipt['entry']['origin'].pop('profile')
        _write_receipt(authority.persistence, sid, receipt)
        _compact_like_0_22_2(authority.persistence, sid, ['classic-child'])
        for owner in first.session_authorities:
            close_stores_under(owner.persistence.scope.profile_dir)
        second = multiplex_runner(root, homes)
        runners.append(second)
        await initialize_gateway_runtime(second)
        restored = second.session_authorities.for_home(home)
        assert sid in restored.sessions, 'the compacted receipt was paused on cold recovery'
        assert restored.sessions[sid].source.profile == 'alpha'
        after = json.loads(_raw_receipt(restored.persistence, sid))
        assert after['lineage'] == [sid, 'classic-child']
        assert after['entry'] == dict(receipt['entry'], session_id='classic-child')
    finally:
        for runner in runners:
            for owner in runner.session_authorities:
                close_stores_under(owner.persistence.scope.profile_dir)
        for _, h in homes:
            process_ownership.release(h)


@_slow(3)
@given(count=st.integers(1, 3), pick=st.integers(0, 2))
@example(count=1, pick=0)
def test_the_resume_hint_the_tui_prints_opens_the_session(count, pick):
    from hermes_cli.chat_launch import _short_resume_id
    with _home() as home:
        async def run():
            authority = await _boot(home, 'first')
            sids = [_create(authority, home, request_id=f'r{i}') for i in range(count)]
            sid = sids[pick % count]
            with open_persistence_reader(Path(store_location(authority.persistence.scope))) as reader:
                hint = _short_resume_id(reader, sid)
            assert hint != sid and len(hint) == 22
            reply = await _call(authority, 'session.resume', hint)
            assert 'error' not in reply, reply
            assert reply['result']['session_id'] == sid
        _drive(run())


# --- resume and read by a physical segment ---------------------------------------------------

def _publish(db, parent, child, source):
    history = [{'role': 'user', 'content': 'retained'}, {'role': 'assistant', 'content': 'history'}]
    assert db.coordination.try_acquire_compression_lock(session_id=parent, holder='fixture')
    try:
        db.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source=source),
                                             [NewMessage.from_live(m) for m in history],
                                             compression_lock_holder='fixture')
    finally:
        db.coordination.release_compression_lock(session_id=parent, holder='fixture')


def _compressed(authority, home, k):
    """A gui conversation compressed ``k`` times on the gateway turn path: the turn re-stamps its row's
    routing peer, the split publishes the child, the split sync re-stamps the child (``source='local'``)."""
    owner = _create(authority, home, source='gui', request_id='lc12')
    live, store = authority.sessions[owner], authority.runner.session_store
    segments = [owner, *(f'child-{i}' for i in range(1, k + 1))]
    for parent, child in itertools.pairwise(segments):
        store._record_gateway_session_peer(parent, live.route, live.source)
        _publish(authority.persistence, parent, child, session_row(authority.persistence, parent)['source'])
        store._record_gateway_session_peer(child, live.route, live.source)
    return segments


@_slow(6)
@given(k=st.integers(1, 3), index=st.integers(0, 3), cold=st.booleans(),
       target=st.sampled_from(['owner', 'intruder', 'stray']))
@example(k=2, index=1, cold=False, target='owner')
@example(k=2, index=2, cold=False, target='owner')
@example(k=2, index=1, cold=True, target='owner')
@example(k=2, index=2, cold=True, target='owner')
@example(k=2, index=2, cold=True, target='intruder')
@example(k=2, index=2, cold=True, target='stray')
def test_resume_by_any_compression_segment_opens_its_owner_for_the_owner_only(k, index, cold, target):
    with _home() as home:
        async def run():
            warm = await _boot(home, 'first')
            segments = _compressed(warm, home, k)
            assert session_row(warm.persistence, segments[-1])['source'] == 'local'
            authority = await _boot(home, 'second') if cold else warm
            segment = segments[min(index, k)]
            if target == 'stray':
                tip = session_row(authority.persistence, segments[-1])
                seed_session(authority.persistence, 'stray', 'local', parent_session_id=segments[-1],
                             model_config={'_branched_from': segments[-1]}, chat_id=tip['chat_id'],
                             user_id=tip['user_id'], session_key=tip['session_key'])
                reply = await _call(authority, 'session.resume', 'stray')
                assert reply['error']['message'] == 'storage_unavailable', reply
                return
            reply = await _call(authority, 'session.resume', segment, user_id=target)
            if target == 'intruder':
                assert reply['error']['message'] == 'permission_denied', reply
                return
            assert 'result' in reply, reply
            assert reply['result']['session_id'] == segments[0]
            assert [m['content'] for m in reply['result']['messages']] == ['retained', 'history']
        _drive(run())


def _stamp_source(db, sid, label):
    """A hosted-room member (``bot_room``) or a cron job runs on a local session whose row carries that label."""
    raw_holder(db)._execute_write(lambda conn: conn.execute('UPDATE sessions SET source=? WHERE id=?', (label, sid)))


_READS = ('session.transcript', 'session.history', 'session.info', 'session.save', 'session.export',
          'session.context_breakdown', 'session.stats', 'session.account_usage')


@_slow(2)
@given(label=st.sampled_from(['local', 'bot_room', 'cron']), cold=st.booleans())
@example(label='local', cold=False)
@example(label='local', cold=True)
@example(label='bot_room', cold=False)
@example(label='bot_room', cold=True)
@example(label='cron', cold=False)
@example(label='cron', cold=True)
def test_resume_and_reads_by_a_reset_segment_answer_for_the_owner(label, cold):
    from gateway.session import SessionEntry
    with _home() as home:
        async def run():
            warm = await _boot(home, 'first')
            owner = _create(warm, home, source='gui', request_id='room')
            db, live = warm.persistence, warm.sessions[owner]
            warm.runner.session_store._record_gateway_session_peer(owner, live.route, live.source)
            _stamp_source(db, owner, label)
            old = SessionEntry.from_dict(db.bindings.receipt(owner).entry)
            segment = '20261217_161843_cebd12f5'
            entry = SessionEntry(old.session_key, segment, old.created_at, old.updated_at, origin=old.origin,
                                 platform=old.platform, chat_type=old.chat_type, is_fresh_reset=True)
            db.bindings.reset_target(epoch=warm.epoch, parent_session_id=owner, entry=entry.to_dict())
            _stamp_source(db, segment, label)
            db.messages.append_batch(segment, [NewMessage.from_live({'role': 'user', 'content': 'after-the-reset'})])
            authority = await _boot(home, 'second') if cold else warm
            reply = await _call(authority, 'session.resume', segment)
            assert 'result' in reply, reply
            assert reply['result']['session_id'] == owner
            for method in _READS:
                reply = await _call(authority, method, segment)
                assert 'result' in reply, (method, reply)
                if method in ('session.transcript', 'session.history', 'session.export'):
                    assert 'after-the-reset' in json.dumps(reply['result']), (method, reply)
        _drive(run())


@_slow(3)
@given(label=st.sampled_from([None, 'bot_room', 'cron']))
@example(label=None)
@example(label='bot_room')
@example(label='cron')
def test_an_unadopted_tip_is_read_and_caught_up_by_the_owner_id(label):
    """The owner id never goes through ``resolve_local_target``, which rightly refuses a tip no lineage owns."""
    with _home() as home:
        async def run():
            warm = await _boot(home, 'first')
            owner = _create(warm, home, source='gui', request_id='tip')
            db, live = warm.persistence, warm.sessions[owner]
            warm.runner.session_store._record_gateway_session_peer(owner, live.route, live.source)
            row = session_row(db, owner)
            db.sessions.end(owner, 'compression')
            seed_session(db, 'unadopted-tip', row['source'], parent_session_id=owner)
            if label is not None:
                _stamp_source(db, owner, label)
                _stamp_source(db, 'unadopted-tip', label)
            for method in ('session.context_breakdown', 'session.info'):
                reply = await _call(warm, method, owner)
                assert 'result' in reply, (method, reply)
            if label is None:
                return  # a ``local`` owner row resumes through resolve_local_target (the segment path)
            first = await _call(warm, 'session.resume', owner)
            if 'error' in first:
                assert first['error']['message'] == 'storage_unavailable', first
                await _settle(warm)
            reply = await _call(warm, 'session.resume', owner)
            assert 'result' in reply, reply
            assert reply['result']['session_id'] == owner
        _drive(run())


@_slow(4)
@given(source=st.sampled_from(['cli', 'tui', 'gui']), k=st.integers(1, 3), index=st.integers(0, 3))
@example(source='cli', k=1, index=0)
@example(source='tui', k=1, index=1)
@example(source='gui', k=2, index=0)
def test_resume_of_a_legacy_terminal_chain_opens_its_adopted_tip(source, k, index):
    """A pre-authority cli/tui/gui row (no receipt, no route) compressed ``k`` times: resume by any
    segment is remapped to the lineage tip, which legacy adoption makes the logical owner."""
    with _home() as home:
        async def run():
            db = _runner(home).session_store.persistence
            seed_session(db, 'old', source, model='frozen', cwd=str(home))
            seed_messages(db, 'old', {'role': 'user', 'content': 'before compression'})
            segments = ['old', *(f'old-{i}' for i in range(1, k + 1))]
            for parent, child in itertools.pairwise(segments):
                _publish(db, parent, child, source)
            close_stores_under(home)
            authority = await _boot(home, 'first')
            reply = await _call(authority, 'session.resume', segments[min(index, k)])
            assert 'result' in reply, reply
            assert reply['result']['session_id'] == segments[-1]
            assert [m['content'] for m in reply['result']['messages'] if not m.get('archived')] == \
                ['retained', 'history']
            assert authority.persistence.bindings.receipt(segments[-1]).entry['session_id'] == segments[-1]
        _drive(run())
