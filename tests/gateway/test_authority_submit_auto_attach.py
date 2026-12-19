"""A first session.submit on a socket the session was never subscribed on still answers.

``session.create`` may ride one websocket while the client's first prompt leaves on a sibling
connection of the same subject: the server-side resume subscribed only the creating transport, so
the submitter's own connection was never attached and its submit answered a bare
``permission_denied`` — logged only at DEBUG, invisible to the user. ``AuthorityConnection.submit``
now auto-attaches an actor entitled to read the session (the exact grant ``session.resume`` gives
any viewer) before anything else. The refusal an unentitled actor gets must not change.
"""
from types import SimpleNamespace

import pytest

from persistence.core.errors import AuthorityRefusal as RuntimeStoreError
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.fixture
def authority(tmp_path, monkeypatch):
    """A live authority with one mounted telegram session and a stand-in turn runner.

    Mirrors tests/gateway/test_admission_results.py: the submit path under test is real
    (authorize, attach, admit, the durable FIFO); only the agent turn is a stand-in.
    """
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession, SessionAuthority

    db = storage_handle(tmp_path)
    seed_session(db, 's', 'telegram', user_id='human')
    epoch = db.runtime.begin_epoch(instance_id='owner')

    async def handle(event):
        return 'ok'

    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                             _adapter_for_source=lambda source: None, _handle_message=handle)
    authority = SessionAuthority(runner, profile_id='p', instance_id='owner', epoch=epoch, persistence=db)
    authority.sessions['s'] = LiveSession(
        SessionSource(platform=Platform.TELEGRAM, chat_id='c', user_id='human'), 'route')
    yield authority
    db.close()


@pytest.mark.asyncio
async def test_a_first_submit_on_a_sibling_socket_auto_attaches_and_admits(authority):
    """The prompt that lands on a never-subscribed connection is admitted, and the connection ends
    up subscribed exactly as if it had resumed first."""
    from gateway.session_controls import AuthorityConnection
    from gateway.session_contract import SessionRef
    from persistence.sqlite.authority._admission_store import get_session_admission

    connection = AuthorityConnection(authority, object(), {'user_id': 'human'})
    assert connection.subscriptions == {}  # session.create rode another socket

    result = await connection.submit(SessionRef('p', 's'), {'text': 'hello', 'submission_id': 'r1'})
    assert result['admission_id']
    assert 's' in connection.subscriptions
    from tests.fixtures.storage_holder import raw_holder
    row = get_session_admission(raw_holder(authority.persistence), admission_id=result['admission_id'])
    assert row['status'] in ('queued', 'started')


@pytest.mark.asyncio
async def test_an_actor_without_session_read_is_still_refused(authority):
    """Auto-attach grants session:read's floor, nothing more: an actor the session's read fence
    refuses still gets permission_denied, never an admission."""
    from gateway.session_controls import AuthorityConnection
    from gateway.session_contract import SessionRef

    connection = AuthorityConnection(authority, object(),
                                     {'user_id': 'human', 'capabilities': ['session:submit']})
    with pytest.raises(RuntimeStoreError, match='permission_denied'):
        await connection.submit(SessionRef('p', 's'), {'text': 'hello', 'submission_id': 'r2'})
    assert 's' not in connection.subscriptions


@pytest.mark.asyncio
async def test_events_missed_before_a_sibling_submit_still_reach_the_reconnected_client(tmp_path, monkeypatch):
    """Reconnect: replay, then a submit, then resume. The submit's attach is this socket's join,
    so it owes the events published since the replay."""
    from tests.gateway.test_tui_detach_end_stamp import _call, _native, _owner
    from tests.waiting import async_wait_until

    _db, owner = await _owner(tmp_path, monkeypatch)
    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    sid = (await _call(_native(owner, tmp_path), 'session.create', request_id='c1'))['session_id']
    client = _native(owner, tmp_path)
    frames = []
    client.transport.write = lambda frame: frames.append(frame) or True
    stream = owner.sessions[sid].event_stream
    epoch, sequence = stream.watermark()
    await _call(client, 'session.events.since', session_id=sid, replay_epoch=epoch, last_sequence=sequence)
    stream.publish(sid, {'marker': 'zq-gap-frame'}, event_type='session.info')

    await _call(client, 'prompt.submit', session_id=sid, text='hello', submission_id='r1')
    await _call(client, 'session.resume', session_id=sid)

    await async_wait_until(lambda: any('zq-gap-frame' in str(f) for f in frames), timeout=5)
