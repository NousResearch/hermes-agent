"""``session.resume`` reads storage with no stream lock and joins under it (``SessionEvents.read_then_lock``).

The stream lock is the one the owner loop takes for every frame, approval and session list: it guards
in-memory state only (``persistence.core.io_guard``). A resume used to read the transcript, receipts and
pending rows under it, so a slow SQLite read stalled the loop until the liveness watchdog restarted the
gateway. The read now runs in a worker; the join is checked against the durable watermark, which per-token
chunks do not move.

Real store, authority, local session and ``AuthorityConnection.resume`` (tests/gateway/test_resume_omit_messages).
"""
import asyncio
import threading
import time
from dataclasses import replace

import pytest

from persistence.core.io_guard import held_sections
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_resume_omit_messages import _local_session, _resume

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")


def _reads(monkeypatch, authority, during=None):
    """Count ``_read_attach`` calls; *during(n)* runs in the worker after read *n* (0-based)."""
    read_attach, calls = authority._read_attach, []

    def counted(*args):
        assert held_sections() == (), 'the resume read storage under an in-memory lock'
        facts = read_attach(*args)
        calls.append(threading.get_ident())
        if during is not None:
            during(len(calls) - 1)
        return facts
    monkeypatch.setattr(authority, '_read_attach', counted)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize('omit', [False, True])
async def test_resume_joins_on_its_first_read_while_the_reply_streams_tokens(tmp_path, monkeypatch, omit):
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    seed_messages(authority.persistence, physical, {'role': 'user', 'content': 'Q'})
    stream = authority.sessions[ref.session_id].event_stream

    def stream_tokens(_):
        for event_type in ('message.delta', 'reasoning.delta', 'thinking.delta'):
            stream.publish(ref.session_id, {'text': 't'}, event_type=event_type)
    calls = _reads(monkeypatch, authority, stream_tokens)
    reply = await _resume(authority, actor, ref, omit_messages=omit)
    assert len(calls) == 1 and calls[0] != threading.get_ident()  # one read, in a worker
    assert [row['content'] for row in reply['messages']] == ([] if omit else ['Q'])
    assert reply['last_sequence'] == stream.sequence  # joins after the chunks it read past



@pytest.mark.asyncio
@pytest.mark.parametrize('omit', [False, True])
async def test_resume_joins_on_first_read_during_ephemeral_progress_and_subagent_frames(tmp_path, monkeypatch, omit):
    """Busy /goal and subagent runs fire continuous progress, step, usage and subagent frames that
    never mutate stored state; they must not livelock ``attach`` into ``Overtaken``."""
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    seed_messages(authority.persistence, physical, {'role': 'user', 'content': 'Q'})
    stream = authority.sessions[ref.session_id].event_stream

    def publish_ephemeral(_):
        for event_type in (
            'tool.generating', 'tool.progress', 'tool.output_risk', 'agent.step', 'agent.print',
            'subagent.started', 'subagent.progress',
        ):
            stream.publish(ref.session_id, {'name': 'terminal'}, event_type=event_type)
    calls = _reads(monkeypatch, authority, publish_ephemeral)
    reply = await _resume(authority, actor, ref, omit_messages=omit)
    assert len(calls) == 1
    assert reply['last_sequence'] == stream.sequence


@pytest.mark.asyncio
@pytest.mark.parametrize('event_type', ['tool.start', 'tool.complete', 'message.interim', 'todo.updated', 'status.update'])
async def test_transcript_only_frames_do_not_overtake_omitted_resume_but_re_read_full_history(
    tmp_path, monkeypatch, event_type
):
    """``tool.start``, ``tool.complete``, ``message.interim``, ``todo.updated``, and ``status.update``
    can follow a stored transcript write without changing session handle, pending admissions, or
    prompts: ``omit_messages=True`` joins on read 1, while ``omit_messages=False`` re-reads so the
    full snapshot never misses the newly persisted row."""
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    stream = authority.sessions[ref.session_id].event_stream

    def publish_mid_turn(n):
        if n == 0:
            seed_messages(authority.persistence, physical, {'role': 'assistant', 'content': f'row-{event_type}'})
            stream.publish(ref.session_id, {'name': 'read_file'}, event_type=event_type)

    omitted_calls = _reads(monkeypatch, authority, publish_mid_turn)
    omitted_reply = await _resume(authority, actor, ref, omit_messages=True)
    assert len(omitted_calls) == 1
    assert omitted_reply['messages_omitted'] is True

    full_calls = _reads(monkeypatch, authority, publish_mid_turn)
    full_reply = await _resume(authority, actor, ref, omit_messages=False)
    assert len(full_calls) == 2
    assert any(row['content'] == f'row-{event_type}' for row in full_reply['messages'])


@pytest.mark.asyncio
async def test_compacted_status_update_invalidates_omitted_resume_so_child_target_is_read(tmp_path, monkeypatch):
    """Rotating compaction announces ``status.update`` with ``kind='compacted'``; ``attach(history=False)``
    must re-read so ``_resume_transcript`` resolves the rotated child transcript rather than the parent."""
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    stream = authority.sessions[ref.session_id].event_stream
    seed_messages(authority.persistence, physical, {'role': 'user', 'content': 'before compaction'})

    def emit_compacted(n):
        if n == 0:
            stream.publish(ref.session_id, {'kind': 'compacted', 'text': 'Compacted'}, event_type='status.update')

    calls = _reads(monkeypatch, authority, emit_compacted)
    reply = await _resume(authority, actor, ref, omit_messages=True)
    assert len(calls) == 2
    assert reply['messages_omitted'] is True
@pytest.mark.asyncio
async def test_a_durable_frame_during_the_read_makes_the_resume_read_again(tmp_path, monkeypatch):
    """A message completing during the read may be missing from it while its frame is already past the join:
    the resume reads again rather than lose it."""
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    stream = authority.sessions[ref.session_id].event_stream

    def completes_once(n):
        if n == 0:
            seed_messages(authority.persistence, physical, {'role': 'assistant', 'content': 'A'})
            stream.publish(ref.session_id, {'text': 'A'})  # message.complete
    calls = _reads(monkeypatch, authority, completes_once)
    reply = await _resume(authority, actor, ref)
    assert len(calls) == 2
    assert [row['content'] for row in reply['messages']] == ['A']
    assert reply['last_sequence'] == stream.sequence


@pytest.mark.asyncio
async def test_a_resume_overtaken_on_every_read_answers_storage_unavailable(tmp_path, monkeypatch):
    from gateway.session_events import READ_THEN_LOCK_READS
    from persistence.core.errors import AuthorityRefusal
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    stream = authority.sessions[ref.session_id].event_stream
    calls = _reads(monkeypatch, authority, lambda _: stream.publish(ref.session_id, {'text': 'x'}))
    with pytest.raises(AuthorityRefusal) as refused:
        await _resume(authority, actor, ref)
    assert refused.value.reason == 'storage_unavailable' and len(calls) == READ_THEN_LOCK_READS


@pytest.mark.asyncio
@pytest.mark.parametrize('omit', [False, True])
async def test_a_slow_resume_read_never_holds_the_stream_lock_other_loop_work_needs(tmp_path, monkeypatch, omit):
    """The watchdog stall: the read waits on SQLite while the loop serves another request that takes the
    session's stream lock (a session list's prompt snapshot)."""
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    reading, release = threading.Event(), threading.Event()

    def slow_storage(_):
        reading.set()
        release.wait(5)
    _reads(monkeypatch, authority, slow_storage)
    resume = asyncio.create_task(_resume(authority, actor, ref, omit_messages=omit))
    try:
        assert await asyncio.to_thread(reading.wait, 5)
        started = time.monotonic()
        live.controls.snapshot(ref.session_id, None)  # takes the stream lock on the loop
        assert time.monotonic() - started < 2.0
    finally:
        release.set()
    reply = await asyncio.wait_for(resume, 10)
    assert reply['stored_session_id'] == ref.session_id


@pytest.mark.asyncio
async def test_concurrent_pending_publishes_never_paint_an_older_read_over_a_newer_one(tmp_path, monkeypatch):
    """``_publish_pending`` reads with no lock; the read that started last wins even when it finishes first."""
    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    frames, revisions = [], iter(['old', 'new'])
    handle_and_rows, slow_started, release = authority._handle_and_rows, threading.Event(), threading.Event()

    def handle_with(*args):
        revision = next(revisions)
        if revision == 'old':
            slow_started.set()
            release.wait(5)
        handle, rows = handle_and_rows(*args)
        return replace(handle, revision=revision), rows
    monkeypatch.setattr(authority, '_handle_and_rows', handle_with)
    monkeypatch.setattr(live.event_stream, 'publish', lambda sid, payload, **k: frames.append(payload['revision']))
    older = threading.Thread(target=authority._publish_pending, args=(ref,))
    older.start()
    assert await asyncio.to_thread(slow_started.wait, 5)
    await asyncio.to_thread(authority._publish_pending, ref)
    release.set()
    await asyncio.to_thread(older.join, 5)
    assert frames == ['new']


@pytest.mark.asyncio
@pytest.mark.parametrize('claimed_after', [0, 1])
@pytest.mark.parametrize('reader', ['attach', 'resume', 'publish'])
async def test_running_and_the_turn_start_come_from_one_read_of_the_ledger(tmp_path, monkeypatch, reader, claimed_after):
    """A claim commits before ``_stamp_claim`` moves the stream watermark, so the fence cannot see one landing during
    a read: a reader that read the ledger once per field answered ``running: False`` with a turn start."""
    authority, actor, ref, _ = await _local_session(tmp_path, monkeypatch)
    live, admissions = authority.sessions[ref.session_id], authority.persistence.admissions
    admissions.admit(epoch=authority.epoch, principal_id='owner', session_id=ref.session_id, request_id='turn',
                     payload={'text': 'hi'})
    pending_rows, reads, claims = authority._pending_rows, [], []

    def claim_at(count):
        if len(reads) == count and not claims:
            claims.append(admissions.claim(epoch=authority.epoch, session_id=ref.session_id))

    def claimed_during(ref_arg):
        claim_at(claimed_after)
        rows = pending_rows(ref_arg)
        reads.append(len(rows))
        claim_at(claimed_after)
        return rows
    monkeypatch.setattr(authority, '_pending_rows', claimed_during)

    def attach():
        handle, pending, *_, turn_started_at = authority._read_attach(ref, live, False, None)
        return handle.execution_state == 'running', turn_started_at, [row.status for row in pending]

    if reader == 'attach':
        answer = await asyncio.to_thread(attach)
    elif reader == 'resume':
        reply = await _resume(authority, actor, ref, omit_messages=True)
        assert reply['info']['turn_started_at'] == reply['turn_started_at']
        answer = reply['running'], reply['turn_started_at'], [row['status'] for row in reply['pending']]
    else:
        frames = []
        monkeypatch.setattr(live.event_stream, 'publish', lambda sid, payload, **k: frames.append(payload))
        await asyncio.to_thread(authority._publish_pending, ref)
        [frame] = frames
        answer = frame['running'], frame['turn_started_at'], [row['status'] for row in frame['pending']]
    [claim] = claims
    assert answer == ((True, claim.started_at, ['started']) if claimed_after == 0 else (False, None, ['queued']))


@pytest.mark.asyncio
async def test_publish_pending_never_emits_an_overtaken_stale_snapshot(tmp_path, monkeypatch):
    """When a durable frame overtakes every read, ``_publish_pending`` must not paint the known-stale
    snapshot as the final ``session.info`` frame."""
    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    info_frames = []
    loop = asyncio.get_running_loop()
    published = asyncio.Event()
    real_publish = live.event_stream.publish

    def record_publish(sid, payload, **kwargs):
        if kwargs.get('event_type') == 'session.info':
            info_frames.append(payload)
            loop.call_soon_threadsafe(published.set)
        return real_publish(sid, payload, **kwargs)

    monkeypatch.setattr(live.event_stream, 'publish', record_publish)
    real_handle = authority._handle_and_rows

    overtaking = True

    def overtake_while_busy(*args):
        h = real_handle(*args)
        if overtaking:
            real_publish(ref.session_id, {'text': 'durable'})  # advances durable_sequence mid-read
        return h

    monkeypatch.setattr(authority, '_handle_and_rows', overtake_while_busy)
    authority._publish_pending(ref)
    assert info_frames == []  # never emits a known-stale snapshot
    overtaking = False
    await asyncio.wait_for(published.wait(), 2.0)
    assert len(info_frames) == 1  # coalesced retry converges once contention subsides


@pytest.mark.asyncio
async def test_pending_retry_wakes_bot_receipts_on_event_loop(tmp_path, monkeypatch):
    """When ``_schedule_pending_retry`` runs ``_publish_pending`` in a worker thread,
    ``wake_bot_receipts`` hops back onto ``authority._loop`` instead of crashing with
    ``RuntimeError: no running event loop``."""
    from gateway import session_bot

    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    refreshed = asyncio.Event()
    calls = []

    async def fake_refresh(auth, home, key):
        calls.append((home, key))
        refreshed.set()

    monkeypatch.setattr(session_bot, 'refresh_receipt', fake_refresh)

    real_handle = authority._handle_and_rows
    overtaking = True

    def overtake_then_clear(*args):
        h = real_handle(*args)
        if overtaking:
            live.event_stream.publish(ref.session_id, {'text': 'durable'})
        return h

    monkeypatch.setattr(authority, '_handle_and_rows', overtake_then_clear)
    authority._publish_pending(ref)
    # Register the bot receipt AFTER the initial loop-side publish so only the worker-thread retry can wake it.
    authority._bot_receipt_index = {'k1': ('home1', ref.session_id)}
    overtaking = False
    await asyncio.wait_for(refreshed.wait(), 2.0)
    assert calls == [('home1', 'k1')]


@pytest.mark.asyncio
async def test_stop_authority_work_cancels_pending_retry_timer(tmp_path, monkeypatch):
    """Profile shutdown cancels armed ``pending_retry_timer`` handles and prevents new retries."""
    from gateway.run_runtime import _authority_tasks
    from gateway.session_runtime_workers import stop_authority_work

    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    authority._schedule_pending_retry(live, ref)
    # Yield once so call_soon_threadsafe(_arm_timer) installs live.pending_retry_timer.
    await asyncio.sleep(0)
    assert live.pending_retry_timer is not None
    stop_authority_work(authority)
    assert live.pending_retry_timer is None
    assert live.pending_retry_scheduled is False
    assert _authority_tasks(authority) is not None


@pytest.mark.asyncio
async def test_join_authority_work_waits_for_running_retry_thread_after_task_cancel(tmp_path, monkeypatch):
    """Even if ``pending_retry_task`` is cancelled, ``join_authority_work`` still waits for the
    physically running retry thread registered via ``track_owner_thread`` before releasing ownership."""
    from gateway.session_runtime_workers import join_authority_work

    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    worker_entered = threading.Event()
    release_worker = threading.Event()

    def blocked_publish(ref_arg):
        worker_entered.set()
        release_worker.wait(10.0)

    monkeypatch.setattr(authority, '_publish_pending', blocked_publish)
    authority._schedule_pending_retry(live, ref)
    assert await asyncio.to_thread(worker_entered.wait, 2.0)

    task = live.pending_retry_task
    assert task is not None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    try:
        with pytest.raises(TimeoutError):
            await join_authority_work(authority, 2.0)
    finally:
        release_worker.set()

    await join_authority_work(authority, 2.0)


@pytest.mark.asyncio
async def test_failed_retry_thread_start_does_not_block_shutdown(tmp_path, monkeypatch):
    """If ``worker.start()`` raises, the unstarted thread is untracked so ``join_authority_work``
    does not hang waiting on a thread that never started."""
    from gateway.session_runtime_workers import join_authority_work, owner_threads

    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    live = authority.sessions[ref.session_id]
    started_failed = asyncio.Event()

    real_start = threading.Thread.start

    def boom_start(self):
        if self.name.startswith('pending-retry-'):
            started_failed.set()
            raise RuntimeError('cannot start thread')
        return real_start(self)

    monkeypatch.setattr(threading.Thread, 'start', boom_start)
    authority._schedule_pending_retry(live, ref)
    await asyncio.wait_for(started_failed.wait(), 2.0)
    await asyncio.sleep(0)
    assert owner_threads(authority) == []
    await join_authority_work(authority, 2.0)
