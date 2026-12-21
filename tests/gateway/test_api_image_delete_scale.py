"""Deleting a session and recovering API turns stay under SQLite's expression limit (#140090)."""
import sqlite3

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.session_api_turn import admit_api_turn, recover_api_turns
from gateway.session_ingress_media import _media_root
from tests.fixtures.storage_seed import seed_messages, seed_session


def _plant(count):
    """``count`` retained API images, digests ordered so the last sorts last."""
    root = _media_root()
    planted = []
    for index in range(count):
        digest = f'{index:064x}'
        directory = root / digest
        directory.mkdir(parents=True)
        path = directory / f'api_{digest[:32]}.png'
        path.write_bytes(b'img' + index.to_bytes(4, 'big'))
        planted.append((digest, path))
    return planted


def _mention(owner, digest, name):
    seed_session(owner.persistence, 'keeper', 'cli')
    seed_messages(owner.persistence, 'keeper', {'role': 'user', 'content': f'notes {digest}/{name}'})


def _join_startup_sweeps(timeout=30.0):
    """Startup image collection runs off the event loop; wait for it before asserting on files."""
    import threading
    for thread in threading.enumerate():
        if thread.name == 'api-image-startup-sweep':
            thread.join(timeout)
            assert not thread.is_alive(), 'startup image sweep did not finish'


def _remaining(planted):
    return [digest for digest, path in planted if path.exists()]


def _settle_text(api, owner, session_id):
    _, _, row = admit_api_turn(
        api, session_id=session_id, request_id='turn-' + session_id,
        user_message='hello', conversation_history=[])
    started = owner.persistence.admissions.claim(epoch=owner.epoch, session_id=row['target_session_id'])
    owner.persistence.admissions.settle(
        epoch=owner.epoch, admission_id=row['admission_id'],
        generation=started.generation, outcome='completed')
    return row


async def _delete(api, session_id):
    app = web.Application()
    app.router.add_delete('/api/sessions/{session_id}', api._handle_delete_session)
    async with TestClient(TestServer(app)) as client:
        deleted = await client.delete('/api/sessions/' + session_id)
        return deleted.status, await deleted.text()


# A locked store raises ``OperationalError``; a corrupt one raises its parent ``DatabaseError``.
_STORE_ERRORS = [sqlite3.OperationalError('database is locked'),
                 sqlite3.DatabaseError('database disk image is malformed')]


def _exploding(error):
    def explode(conn, references, after_id=0):
        raise error
    return explode


@pytest.mark.asyncio
@pytest.mark.parametrize('count', [10, 1010])
async def test_delete_session_with_many_api_images_succeeds(api, owner, count):
    """The history scan's statement does not grow with the image count, so a thousand images
    do not 500 the delete, and only the image a transcript still names stays."""
    _settle_text(api, owner, 'chat')
    planted = _plant(count)
    kept_digest, kept_path = planted[-1]
    _mention(owner, kept_digest, kept_path.name)
    status, body = await _delete(api, 'chat')
    assert status == 200, body
    assert owner.persistence.sessions.get('chat') is None
    assert _remaining(planted) == [kept_digest]


@pytest.mark.asyncio
@pytest.mark.parametrize('error', _STORE_ERRORS, ids=type)
async def test_a_cleanup_failure_after_the_delete_committed_is_not_a_500(api, owner, monkeypatch, error):
    """The session is already gone when the image sweep runs: its failure is logged and the
    files stay for the next sweep, but the finished delete answers 200."""
    _settle_text(api, owner, 'chat')
    planted = _plant(1)
    monkeypatch.setattr('persistence.sqlite.authority._admission_media._history_mentions', _exploding(error))
    status, body = await _delete(api, 'chat')
    assert status == 200, body
    assert owner.persistence.sessions.get('chat') is None
    assert _remaining(planted) == [planted[0][0]]


def test_startup_recovery_survives_a_thousand_api_images(api, owner, monkeypatch):
    """Image collection at startup must not abort recovery of a queued API turn."""
    _, _, row = admit_api_turn(
        api, session_id='queued', request_id='queued-turn',
        user_message='pending', conversation_history=[])
    assert row['status'] == 'queued'
    planted = _plant(1010)
    kept_digest, kept_path = planted[-1]
    _mention(owner, kept_digest, kept_path.name)
    scheduled = []
    monkeypatch.setattr(owner, '_schedule', lambda ref: scheduled.append(ref.session_id))
    recover_api_turns(api)
    assert scheduled == ['queued']
    _join_startup_sweeps()
    assert _remaining(planted) == [kept_digest]


@pytest.mark.parametrize('error', _STORE_ERRORS, ids=type)
def test_startup_recovery_continues_when_image_collection_fails(api, owner, monkeypatch, caplog, error):
    """A collection error is logged and skipped, never a reason to leave queued turns unscheduled."""
    admit_api_turn(
        api, session_id='queued', request_id='queued-turn',
        user_message='pending', conversation_history=[])
    _plant(1)
    monkeypatch.setattr('persistence.sqlite.authority._admission_media._history_mentions', _exploding(error))
    scheduled = []
    monkeypatch.setattr(owner, '_schedule', lambda ref: scheduled.append(ref.session_id))
    recover_api_turns(api)
    assert scheduled == ['queued']
    _join_startup_sweeps()
    assert 'API image collection failed' in caplog.text


def test_startup_image_collection_never_blocks_recovery(api, owner, monkeypatch):
    """The sweep reads every transcript row: on a large store that took minutes and, run inline on
    the event loop, outlasted the liveness watchdog so every restart died with exit 75. Recovery
    (and so the loop) must return while collection is still running."""
    import threading
    import time
    admit_api_turn(api, session_id='queued', request_id='queued-turn',
                   user_message='pending', conversation_history=[])
    planted = _plant(3)
    release, entered = threading.Event(), threading.Event()
    from persistence.sqlite.authority import _admission_media
    real = _admission_media._history_mentions

    def slow_scan(conn, references, after_id=0):
        entered.set()
        assert release.wait(10.0)
        return real(conn, references, after_id)
    monkeypatch.setattr(_admission_media, '_history_mentions', slow_scan)
    scheduled = []
    monkeypatch.setattr(owner, '_schedule', lambda ref: scheduled.append(ref.session_id))
    started = time.monotonic()
    recover_api_turns(api)
    assert time.monotonic() - started < 2.0, 'startup recovery waited for the history scan'
    assert scheduled == ['queued']
    assert entered.wait(5.0), 'the startup sweep never ran'
    recover_api_turns(api)  # an adapter reconnect re-runs recovery while the sweep still scans
    assert sum(t.name == 'api-image-startup-sweep' and t.is_alive() for t in threading.enumerate()) == 1
    assert len(_remaining(planted)) == 3
    release.set()
    _join_startup_sweeps()
    assert _remaining(planted) == []


@pytest.mark.asyncio
async def test_profile_retirement_waits_for_its_startup_image_sweep(api, owner, monkeypatch):
    """The off-loop sweep is the profile's work: retirement answering True releases the profile's
    store and reservation, so a sweep still running after that deletes files under a home the
    gateway no longer owns. Retirement holds ownership until the sweep ended."""
    import asyncio
    import threading
    from gateway.run_runtime import _retire_profile_authority
    from gateway.session_api_turn import recover_authority_api_turns
    planted = _plant(2)
    release, entered = threading.Event(), threading.Event()
    from persistence.sqlite.authority import _admission_media
    real = _admission_media._history_mentions

    def slow_scan(conn, references, after_id=0):
        entered.set()
        assert release.wait(10.0)
        return real(conn, references, after_id)
    monkeypatch.setattr(_admission_media, '_history_mentions', slow_scan)
    recover_authority_api_turns(api, owner)
    assert await asyncio.to_thread(entered.wait, 5.0), 'the startup sweep never ran'
    try:
        assert await _retire_profile_authority(owner, timeout=0.3) is False, 'retired with its sweep still running'
        assert len(_remaining(planted)) == 2
    finally:
        release.set()
    assert await _retire_profile_authority(owner, timeout=10.0) is True
    assert _remaining(planted) == []


@pytest.mark.asyncio
async def test_a_sweep_the_host_cannot_start_never_holds_retirement(api, owner, monkeypatch):
    """Greptile 4749548028: a sweep whose thread fails to start is not the profile's running work, and a
    later recovery still starts one."""
    import threading
    from gateway.run_runtime import _retire_profile_authority
    from gateway.session_api_turn import recover_authority_api_turns
    planted = _plant(1)
    real_start = threading.Thread.start

    def refuse_sweep(thread):
        if thread.name == 'api-image-startup-sweep':
            raise RuntimeError("can't start new thread")
        return real_start(thread)
    monkeypatch.setattr(threading.Thread, 'start', refuse_sweep)
    recover_authority_api_turns(api, owner)
    monkeypatch.setattr(threading.Thread, 'start', real_start)
    assert len(_remaining(planted)) == 1
    recover_authority_api_turns(api, owner)
    _join_startup_sweeps()
    assert _remaining(planted) == []
    monkeypatch.setattr(threading.Thread, 'start', refuse_sweep)
    recover_authority_api_turns(api, owner)
    assert await _retire_profile_authority(owner, timeout=2.0) is True
