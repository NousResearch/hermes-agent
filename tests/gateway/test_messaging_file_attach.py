"""Native viewers attach files to resumed messaging sessions without changing their origin."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.session_authority import initialize_session_authority
from gateway.session_controls import AuthorityConnection

# 0.1 seconds of silence, AAC/ADTS generated with ffmpeg (8 kHz mono).
_AUDIO = base64.b64decode('//FsQANf/NwATGF2YzYzLjEuMTAxAAIwQA7/8WxAAX/8ARggBw==')
from tests.gateway.test_authority_cold_route_recovery import _Runner, _seed, _source


@pytest_asyncio.fixture(params=['routed', 'detached'])
async def messaging(request, tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('TERMINAL_CWD', str(tmp_path))
    (home / 'config.yaml').write_text(json.dumps({'terminal': {'cwd': str(workspace)}}))
    _seed(home, 'conversation', _source())
    from gateway.run import GatewayRunner
    runner = _Runner(home)
    runner._profile_name_for_source = GatewayRunner._profile_name_for_source.__get__(runner)
    if request.param == 'detached':
        runner.session_store.get_or_create_session(_source(), force_new=True)
    runner._cached_agent_for = lambda route: None
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id='fixture')
    # Stop at durable admission: no model or platform network call is needed.
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    opened = []

    def connect(identity=None):
        conn = AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None),
                                   identity or {'user_id': 'viewer', 'native_bootstrap': True})
        opened.append(conn)
        return conn

    async def resume(conn):
        reply = await conn.dispatch({'id': 'resume', 'method': 'session.resume',
                                     'params': {'session_id': 'conversation', 'omit_messages': True}})
        assert 'result' in reply, reply
        return reply['result']

    async def attach(conn, **extra):
        return await conn.dispatch({'id': 'attach', 'method': 'file.attach', 'params': {
            'session_id': 'conversation', 'name': '../voice.aac',
            'data_url': 'data:audio/aac;base64,' + base64.b64encode(_AUDIO).decode(), **extra}})

    try:
        yield SimpleNamespace(home=home, workspace=workspace, authority=authority,
                              connect=connect, resume=resume, attach=attach)
    finally:
        for conn in opened:
            await conn.close()
        runner._session_db.close()


@pytest.mark.asyncio
async def test_resumed_messaging_attachment_is_durable_and_submittable(messaging):
    env = messaging
    conn = env.connect()
    await env.resume(conn)
    reply = await env.attach(conn)
    assert 'result' in reply, reply
    attached = reply['result']
    stored = Path(attached['path'])
    assert stored.parent == env.home / 'attachments'
    assert stored.read_bytes() == _AUDIO
    assert stored.name == 'voice.aac'
    assert attached['ref_text'].startswith('@file:')
    submitted = await conn.dispatch({'id': 'submit', 'method': 'prompt.submit', 'params': {
        'session_id': 'conversation', 'submission_id': 'fixture-submit', 'text': attached['ref_text']}})
    assert 'result' in submitted, submitted
    receipt = submitted['result']
    row = env.authority.persistence.admissions.get(admission_id=receipt['admission_id'])
    assert row.payload['text'] == attached['ref_text']
    assert env.authority.sessions['conversation'].source.platform.value == 'telegram'
    fresh = env.connect()
    await env.resume(fresh)
    retried = await env.attach(fresh)
    assert 'result' in retried, retried
    assert Path(retried['result']['path']).read_bytes() == stored.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize('case,reason', [
    ('unsubscribed', 'permission_denied'),
    ('read-only', 'permission_denied'),
    ('foreign-profile', 'profile_mismatch'),
    ('client-cwd', 'invalid_params'),
    ('foreign-upload', 'permission_denied'),
    ('traversal-upload', 'invalid_params'),
    ('missing-workspace', 'storage_unavailable'),
    ('missing-owner-home', 'storage_unavailable'),
    ('storage-failure', 'storage_unavailable'),
    ('source-home-mismatch', 'profile_mismatch'),
])
async def test_messaging_attachment_keeps_admission_and_storage_fences(messaging, case, reason):
    import io
    from gateway.session_identity import RoutingIdentity
    from hermes_cli.staged_uploads import publish_staged_upload, staged_upload_descriptor

    env = messaging
    identity = {'user_id': 'viewer', 'capabilities': ['session:read']} if case == 'read-only' else None
    conn = env.connect(identity)
    if case != 'unsubscribed':
        await env.resume(conn)
    def upload_params():
        upload = publish_staged_upload(io.BytesIO(_AUDIO), env.home, 'voice.aac')
        receipt = staged_upload_descriptor(upload, env.home)
        changes = {
            'foreign-upload': {'profile_home': str(env.home.parent / 'foreign')},
            'traversal-upload': {'path': str(env.home / 'uploads' / '..' / 'config.yaml')},
        }
        return {'staged_upload': {**receipt, **changes[case]}}

    def missing_workspace():
        env.workspace.rmdir()
        return {}

    def missing_home():
        env.home.rename(env.home.with_name('removed-home'))
        return {}

    def storage_failure():
        (env.home / 'attachments').write_bytes(b'occupied')
        return {}

    def source_mismatch():
        source = env.authority.sessions['conversation'].source
        source._identity = RoutingIdentity('default', 'other', env.home, env.home.parent / 'other')
        return {}

    setup = {
        'foreign-profile': lambda: {'profile': 'unserved'},
        'client-cwd': lambda: {'cwd': str(env.workspace.parent)},
        'foreign-upload': upload_params,
        'traversal-upload': upload_params,
        'missing-workspace': missing_workspace,
        'missing-owner-home': missing_home,
        'storage-failure': storage_failure,
        'source-home-mismatch': source_mismatch,
    }
    extra = setup.get(case, dict)()
    reply = await env.attach(conn, **extra)
    assert reply.get('error', {}).get('message') == reason, reply
    if case == 'unsubscribed':
        assert reply['error']['data']['field'] == 'subscription'
    assert not (env.home / 'attachments').is_dir()


@pytest.mark.asyncio
async def test_messaging_workspace_and_staged_upload_use_the_owner(messaging):
    import io
    from hermes_cli.staged_uploads import publish_staged_upload, staged_upload_descriptor
    env = messaging
    conn = env.connect()
    await env.resume(conn)
    workspace_file = env.workspace / 'notes.txt'
    workspace_file.write_bytes(b'workspace file')
    reply = await env.attach(conn, path=str(workspace_file), data_url='')
    assert reply['result']['path'] == str(workspace_file), reply
    assert reply['result']['ref_path'] == 'notes.txt'
    upload = publish_staged_upload(io.BytesIO(_AUDIO), env.home, 'voice.aac')
    reply = await env.attach(conn, staged_upload=staged_upload_descriptor(upload, env.home))
    assert 'result' in reply, reply
    stored = Path(reply['result']['path'])
    upload.unlink()
    assert stored.parent == env.home / 'attachments'
    assert stored.read_bytes() == _AUDIO
