"""Unsubscribed session-gated requests carry ``field='subscription'`` and warn once logged.

Clients that reconnect a WebSocket without calling ``session.resume`` first used to receive a bare
``permission_denied`` logged only at DEBUG, indistinguishable from a capability or owner failure
(Refs #165076). Subscription-gated refusals keep ``reason == 'permission_denied'`` and
``error.message == 'permission_denied'`` for backward compatibility, while tagging ``error.data``
with ``field='subscription'`` and ``detail='resume required'`` so clients can resume-and-retry and
operators see the refusal at WARNING in normal logs.
"""
import json
import logging
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.config import GatewayConfig
from gateway.session import SessionStore
from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from tests.gateway.fixtures.storage_handles import storage_handle

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')

_PNG_B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII='
_EXPECTED_SUBSCRIPTION_DATA = {
    'reason': 'permission_denied',
    'field': 'subscription',
    'detail': 'resume required',
}
_BARE_DENIED_DATA = {'reason': 'permission_denied'}


def _verb_params(method: str, sid: str) -> dict:
    payloads = {
        'prompt.submit': {'session_id': sid, 'text': 'hello', 'submission_id': 'sub-1'},
        'prompt.replace_queued': {
            'session_id': sid, 'admission_id': 'adm-1', 'text': 'edited', 'submission_id': 'sub-2',
        },
        'file.attach': {
            'session_id': sid, 'name': 'voice.ogg', 'data_url': 'data:application/octet-stream;base64,aGk=',
        },
        'image.attach_bytes': {'session_id': sid, 'filename': 'shot.png', 'content_base64': _PNG_B64},
        'prompt.background': {'session_id': sid, 'text': 'check status'},
        'prompt.btw': {'session_id': sid, 'text': 'quick question'},
        'preview.restart': {'session_id': sid, 'url': 'http://127.0.0.1:3000'},
        'approval.respond': {'session_id': sid, 'execution_generation': 1, 'prompt_id': 'p1', 'choice': 'once'},
        'clarify.respond': {'session_id': sid, 'execution_generation': 1, 'prompt_id': 'p1', 'answer': 'yes'},
    }
    return dict(payloads[method])


@pytest_asyncio.fixture
async def session_env(tmp_path, monkeypatch):
    """In-process authority with one created local session and a helper to open fresh connections."""
    from gateway import run, session_controls

    monkeypatch.setattr(session_controls, '_STORAGE_REFUSALS', set())

    home = tmp_path / 'home'
    workspace = tmp_path / 'workspace'
    home.mkdir()
    workspace.mkdir()
    config = {'model': {'default': 'fixture'}, 'platform_toolsets': {'gui': []}}
    (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(run, '_hermes_home', home)

    store = SessionStore(home / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(
        session_store=store,
        _session_db=db,
        adapters={},
        _draining=False,
        _evict_cached_agent=lambda route: None,
        _cached_agent_for=lambda route: None,
        _handle_message=None,
        _peek_session_state=lambda key: None,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = SessionAuthority(
        runner,
        profile_id=str(home),
        instance_id='owner',
        persistence=storage_handle(home),
        epoch=db.runtime.begin_epoch(instance_id='owner'),
    )
    runner.session_authority = authority
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)

    opened = []

    def connect(identity=None):
        conn = AuthorityConnection(
            authority,
            SimpleNamespace(write=lambda frame: None),
            identity if identity is not None else {'user_id': 'human'},
        )
        opened.append(conn)
        return conn

    creator = connect()
    created = await creator.dispatch({
        'id': 'create',
        'method': 'session.create',
        'params': {'request_id': 'req-1', 'source': 'gui', 'cwd': str(workspace), 'toolsets': []},
    })
    assert 'result' in created, created
    sid = created['result']['session_id']
    try:
        yield SimpleNamespace(
            home=home,
            workspace=workspace,
            authority=authority,
            creator=creator,
            sid=sid,
            connect=connect,
        )
    finally:
        for conn in opened:
            await conn.close()
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('method', [
    'prompt.submit',
    'prompt.replace_queued',
    'file.attach',
    'image.attach_bytes',
    'prompt.background',
    'prompt.btw',
    'preview.restart',
    'approval.respond',
    'clarify.respond',
])
async def test_unsubscribed_verbs_tag_refusal_with_subscription_and_warn(session_env, caplog, method):
    """Every subscription-gated verb tags unsubscribed refusals and logs at WARNING."""
    fresh = session_env.connect()
    with caplog.at_level(logging.DEBUG, logger='gateway.session_controls'):
        reply = await fresh.dispatch({'id': 1, 'method': method, 'params': _verb_params(method, session_env.sid)})

    assert reply['error']['message'] == 'permission_denied', reply
    assert reply['error']['data'] == _EXPECTED_SUBSCRIPTION_DATA, reply
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        method in line
        and 'permission_denied' in line
        and 'field=subscription' in line
        and 'detail=resume required' in line
        for line in warnings
    ), warnings


@pytest.mark.asyncio
@pytest.mark.parametrize('method', [
    'prompt.submit',
    'file.attach',
    'image.attach_bytes',
    'prompt.background',
    'approval.respond',
    'clarify.respond',
])
@pytest.mark.parametrize('identity', [
    {'user_id': 'human', 'capabilities': ['session:read']},
    {'user_id': 'other'},
], ids=['missing_capability', 'wrong_owner'])
async def test_capability_and_owner_refusals_do_not_tag_subscription(session_env, caplog, method, identity):
    """Subscribed connections failing capability or owner checks still get bare permission_denied."""
    peer = session_env.connect(identity)
    sub_id = 'test-sub'
    peer.subscriptions[session_env.sid] = sub_id
    session_env.authority.sessions[session_env.sid].subscribers[sub_id] = peer.actor

    with caplog.at_level(logging.DEBUG, logger='gateway.session_controls'):
        reply = await peer.dispatch({'id': 2, 'method': method, 'params': _verb_params(method, session_env.sid)})

    assert reply['error']['message'] == 'permission_denied', reply
    assert reply['error']['data'] == _BARE_DENIED_DATA, reply
    assert 'field' not in reply['error']['data']
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.asyncio
async def test_upload_home_and_missing_policy_refusals_do_not_tag_subscription(session_env, monkeypatch, caplog):
    """Unreachable upload home and missing policy refusals stay bare permission_denied."""
    from gateway import session_policy

    with caplog.at_level(logging.DEBUG, logger='gateway.session_controls'):
        bad_home = await session_env.creator.dispatch({
            'id': 3,
            'method': 'file.attach',
            'params': {
                'session_id': session_env.sid,
                'name': 'note.txt',
                'staged_upload': {'profile_home': '/unserved/other/profile', 'path': '/unserved/other/profile/uploads/x'},
            },
        })
    assert bad_home['error']['message'] == 'permission_denied', bad_home
    assert bad_home['error']['data'] == _BARE_DENIED_DATA, bad_home
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: None)
    for method, params in [
        ('file.attach', _verb_params('file.attach', session_env.sid)),
        ('prompt.background', _verb_params('prompt.background', session_env.sid)),
        ('rollback.list', {'session_id': session_env.sid}),
    ]:
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger='gateway.session_controls'):
            reply = await session_env.creator.dispatch({'id': 4, 'method': method, 'params': params})
        assert reply['error']['message'] == 'permission_denied', (method, reply)
        assert reply['error']['data'] == _BARE_DENIED_DATA, (method, reply)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING], method


@pytest.mark.asyncio
async def test_resume_recovers_after_unsubscribed_refusal(session_env, caplog):
    """Reconnected socket is refused with field=subscription until session.resume, then succeeds."""
    reconnected = session_env.connect()
    sid = session_env.sid

    for method in ('file.attach', 'image.attach_bytes', 'prompt.submit'):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='gateway.session_controls'):
            denied = await reconnected.dispatch({'id': 10, 'method': method, 'params': _verb_params(method, sid)})
        assert denied['error']['message'] == 'permission_denied', (method, denied)
        assert denied['error']['data'] == _EXPECTED_SUBSCRIPTION_DATA, (method, denied)
        assert any('field=subscription' in r.getMessage() for r in caplog.records), method

    resumed = await reconnected.dispatch({'id': 11, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert 'result' in resumed, resumed

    attached = await reconnected.dispatch({'id': 12, 'method': 'file.attach', 'params': _verb_params('file.attach', sid)})
    assert attached['result']['attached'] is True, attached

    image = await reconnected.dispatch({
        'id': 13, 'method': 'image.attach_bytes', 'params': _verb_params('image.attach_bytes', sid),
    })
    assert image['result']['attached'] is True, image

    submitted = await reconnected.dispatch({
        'id': 14, 'method': 'prompt.submit', 'params': _verb_params('prompt.submit', sid),
    })
    assert submitted['result']['status'] == 'queued', submitted


@pytest.mark.asyncio
async def test_non_subscription_verbs_do_not_require_resume(session_env):
    """Read/command verbs like rollback.list do not gate on connection.subscriptions."""
    unsubscribed = session_env.connect()
    listed = await unsubscribed.dispatch({
        'id': 20, 'method': 'rollback.list', 'params': {'session_id': session_env.sid},
    })
    assert 'result' in listed, listed


@pytest.mark.asyncio
async def test_repeated_subscription_refusals_warn_once_then_debug(session_env, caplog):
    """A retrying unsubscribed client warns once per (method, profile) and logs repeats at DEBUG."""
    reconnected = session_env.connect()
    with caplog.at_level(logging.DEBUG, logger='gateway.session_controls'):
        for i in range(5):
            denied = await reconnected.dispatch({
                'id': 30 + i, 'method': 'file.attach', 'params': _verb_params('file.attach', session_env.sid),
            })
            assert denied['error']['data'] == _EXPECTED_SUBSCRIPTION_DATA, denied

    refusal_records = [r for r in caplog.records if 'file.attach refused' in r.getMessage()]
    warnings = [r for r in refusal_records if r.levelno == logging.WARNING]
    debugs = [r for r in refusal_records if r.levelno == logging.DEBUG]
    assert len(warnings) == 1, warnings
    assert len(debugs) == 4, debugs
