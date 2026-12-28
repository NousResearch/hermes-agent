"""Native viewers attach files to resumed messaging sessions without changing their origin."""
import base64
from contextlib import asynccontextmanager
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


@asynccontextmanager
async def _messaging(tmp_path, monkeypatch, *, detached=False, terminal=None, gateway_cwd=None, multiplex=None):
    """A cold Telegram conversation of ``home`` and a viewer's way in. ``terminal`` is the profile's
    ``terminal:`` config (default: its cwd is ``workspace``); ``gateway_cwd`` is the process
    ``TERMINAL_CWD`` (default: ``workspace``, as the startup bridge leaves it)."""
    home = tmp_path / 'home'
    home.mkdir()
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('TERMINAL_CWD', str(gateway_cwd or workspace))
    terminal = {'cwd': str(workspace)} if terminal is None else terminal
    (home / 'config.yaml').write_text(json.dumps({'terminal': terminal} if terminal else {}))
    _seed(home, 'conversation', _source())
    from gateway.run import GatewayRunner
    runner = _Runner(home, multiplex)
    runner._profile_name_for_source = GatewayRunner._profile_name_for_source.__get__(runner)
    if detached:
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

    async def context_length(source, session_key):
        return 100_000
    runner._inbound_model_context_length = context_length

    async def turn_text(ref_text):
        """*ref_text* as the lane's turn expands it: its workspace and its profile's read boundary."""
        from gateway.session_authorities import owner_scope
        from gateway.session_context_refs import inbound_references
        with owner_scope(authority):
            text, refusal = await inbound_references(
                runner, authority.sessions['conversation'].source, 'conversation', ref_text)
        assert refusal is None, refusal
        return text

    try:
        yield SimpleNamespace(home=home, workspace=workspace, authority=authority,
                              connect=connect, resume=resume, attach=attach, turn_text=turn_text)
    finally:
        for conn in opened:
            await conn.close()
        runner._session_db.close()


@pytest_asyncio.fixture(params=['routed', 'detached'])
async def messaging(request, tmp_path, monkeypatch):
    async with _messaging(tmp_path, monkeypatch, detached=request.param == 'detached') as env:
        yield env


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
    ('missing-owner-home', 'storage_unavailable'),
    ('storage-failure', 'storage_unavailable'),
    ('source-home-mismatch', 'profile_mismatch'),
    ('local-without-policy', 'permission_denied'),
    ('api-session', 'permission_denied'),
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

    def other_kind(platform):
        # The viewer's own session of a kind that is no messaging lane: no workspace is made up for it.
        from gateway.session_authority import LiveSession
        source = _source(platform)
        source.user_id = conn.actor.subject
        env.authority.runner._adapter_for_source = lambda source: None  # no local adapter holds its policy
        live = env.authority.sessions['conversation']
        env.authority.sessions['conversation'] = LiveSession(source, live.route)
        return {}

    setup = {
        'local-without-policy': lambda: other_kind('local'),
        'api-session': lambda: other_kind('api_server'),
        'foreign-profile': lambda: {'profile': 'unserved'},
        'client-cwd': lambda: {'cwd': str(env.workspace.parent)},
        'foreign-upload': upload_params,
        'traversal-upload': upload_params,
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
    assert reply['result']['ref_path'] == str(workspace_file)
    upload = publish_staged_upload(io.BytesIO(_AUDIO), env.home, 'voice.aac')
    reply = await env.attach(conn, staged_upload=staged_upload_descriptor(upload, env.home))
    assert 'result' in reply, reply
    stored = Path(reply['result']['path'])
    upload.unlink()
    assert stored.parent == env.home / 'attachments'
    assert stored.read_bytes() == _AUDIO


@pytest.mark.asyncio
async def test_in_place_ref_names_the_attached_file_at_the_turn(tmp_path, monkeypatch):
    """A single-profile gateway's lane expands ``@file:`` in the gateway's own ``TERMINAL_CWD``
    (set at startup from the service environment), which the profile's config need not name. An
    in-place ref resolved against the config's placeholder root (the account home) is another
    file in that lane: the turn must read the bytes the viewer attached."""
    account_home, lane_cwd = tmp_path / 'account', tmp_path / 'lane'
    account_home.mkdir()
    lane_cwd.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: account_home))
    (account_home / 'notes.txt').write_text('the attached file')
    (lane_cwd / 'notes.txt').write_text('a different file')
    async with _messaging(tmp_path, monkeypatch, terminal={}, gateway_cwd=lane_cwd) as env:
        conn = env.connect()
        await env.resume(conn)
        reply = await env.attach(conn, path=str(account_home / 'notes.txt'), data_url='')
        assert 'result' in reply, reply
        text = await env.turn_text(reply['result']['ref_text'])
    assert 'the attached file' in text and 'a different file' not in text


@pytest.mark.asyncio
async def test_multiplexed_workspace_is_the_profiles_policy_not_the_process_env(tmp_path, monkeypatch):
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    async with _messaging(tmp_path, monkeypatch, multiplex=True) as env:
        conn = env.connect()
        await env.resume(conn)
        workspace_file = env.workspace / 'notes.txt'
        workspace_file.write_text('workspace file')
        # Set last: a config load re-bridges the profile's cwd into the process env.
        monkeypatch.setenv('TERMINAL_CWD', str(elsewhere))
        reply = await env.attach(conn, path=str(workspace_file), data_url='')
        assert reply['result']['path'] == str(workspace_file) and not reply['result']['uploaded'], reply
        assert 'workspace file' in await env.turn_text(reply['result']['ref_text'])


@pytest.mark.asyncio
@pytest.mark.parametrize('terminal', [
    {'backend': 'docker', 'cwd': '/hermes-test-sandbox-cwd'},
    {'backend': 'ssh', 'cwd': '~/work'},
    {'cwd': 'removed'},
], ids=['sandbox-cwd', 'ssh-cwd', 'removed-folder'])
async def test_workspace_off_this_host_still_takes_the_upload(tmp_path, monkeypatch, terminal):
    """The lane's workspace only decides what is referenced in place. One that is no directory
    here (a container or ssh cwd, a removed folder) holds nothing to reference: the bytes are
    staged in the owner's ``attachments/`` and the absolute ref still expands at the turn."""
    if terminal.get('cwd') == 'removed':
        terminal = {'cwd': str(tmp_path / 'removed')}
    async with _messaging(tmp_path, monkeypatch, terminal=terminal, multiplex=True) as env:
        conn = env.connect()
        await env.resume(conn)
        reply = await env.attach(conn, name='notes.txt', data_url='data:text/plain;base64,'
                                 + base64.b64encode(b'uploaded text').decode())
        assert 'result' in reply, reply
        assert Path(reply['result']['path']).parent == env.home / 'attachments'
        assert 'uploaded text' in await env.turn_text(reply['result']['ref_text'])


@pytest.mark.asyncio
@pytest.mark.parametrize('storage', ['hermes-home', 'workspace'])
async def test_a_sandbox_without_a_cwd_copies_a_picked_home_file(tmp_path, monkeypatch, storage):
    """No host folder is the lane's workspace then (#169914): a file the viewer picks in the account
    home is copied, and the turn reads the copy."""
    account = tmp_path / 'account'
    account.mkdir()
    monkeypatch.setenv('HOME', str(account))
    monkeypatch.setenv('USERPROFILE', str(account))
    (account / 'notes.txt').write_text('the attached file')
    async with _messaging(tmp_path, monkeypatch, terminal={'backend': 'docker'}, multiplex=True) as env:
        (env.home / 'config.yaml').write_text(json.dumps({
            'terminal': {'backend': 'docker'}, 'attachments': {'storage': storage}}))
        conn = env.connect()
        await env.resume(conn)
        reply = await env.attach(conn, path=str(account / 'notes.txt'), data_url='')
        assert 'result' in reply and reply['result']['uploaded'], reply
        assert Path(reply['result']['path']).parent == env.home / 'attachments'
        assert 'the attached file' in await env.turn_text(reply['result']['ref_text'])


@pytest.mark.asyncio
async def test_a_file_in_the_mounted_launch_folder_is_referenced_in_place(tmp_path, monkeypatch):
    """Docker binds the folder the gateway was started in, so the agent sees later edits to the picked file."""
    launch = tmp_path / 'launch'
    launch.mkdir()
    (launch / 'notes.txt').write_text('as picked')
    monkeypatch.chdir(launch)
    terminal = {'backend': 'docker', 'docker_mount_cwd_to_workspace': True}
    async with _messaging(tmp_path, monkeypatch, terminal=terminal, multiplex=True) as env:
        conn = env.connect()
        await env.resume(conn)
        reply = await env.attach(conn, path=str(launch / 'notes.txt'), data_url='')
        assert 'result' in reply and not reply['result']['uploaded'], reply
        (launch / 'notes.txt').write_text('as edited')
        assert 'as edited' in await env.turn_text(reply['result']['ref_text'])


@pytest.mark.asyncio
@pytest.mark.parametrize('case,reason', [
    ('unserved-route', 'profile_mismatch'),
    ('unreadable-policy', 'storage_unavailable'),
])
async def test_multiplexed_refusals_are_typed(tmp_path, monkeypatch, case, reason):
    """A lane routed to a profile this gateway does not serve, and a profile whose terminal policy
    cannot be read, are refusals of the request, never an untyped dispatch failure."""
    async with _messaging(tmp_path, monkeypatch, multiplex=True) as env:
        conn = env.connect()
        await env.resume(conn)
        if case == 'unserved-route':
            env.authority.sessions['conversation'].source.profile = 'unserved'
        else:
            (env.home / 'config.yaml').write_text('terminal: [unclosed')
        reply = await env.attach(conn)
        assert reply.get('error', {}).get('message') == reason, reply
        assert not (env.home / 'attachments').is_dir()


@pytest.mark.asyncio
async def test_a_moved_workspace_never_reads_another_file_for_the_ref(tmp_path, monkeypatch):
    """A lane's workspace is live configuration. A file referenced in place before it moved must
    not become the same-named file of the new workspace at the turn."""
    moved = tmp_path / 'moved'
    moved.mkdir()
    (moved / 'notes.txt').write_text('a different file')
    async with _messaging(tmp_path, monkeypatch) as env:
        conn = env.connect()
        await env.resume(conn)
        (env.workspace / 'notes.txt').write_text('the attached file')
        reply = await env.attach(conn, path=str(env.workspace / 'notes.txt'), data_url='')
        assert 'result' in reply and not reply['result']['uploaded'], reply
        assert 'the attached file' in await env.turn_text(reply['result']['ref_text'])
        monkeypatch.setenv('TERMINAL_CWD', str(moved))
        text = await env.turn_text(reply['result']['ref_text'])
    assert 'outside the allowed workspace' in text and 'a different file' not in text


@pytest.mark.asyncio
async def test_a_tilde_workspace_is_the_directory_the_turn_expands_in(tmp_path, monkeypatch):
    """``terminal.cwd: ~/work`` is the account's ``work`` at the turn. Read unexpanded it is
    ``<daemon cwd>/~/work``, whose files then pass for the workspace's own."""
    account, daemon = tmp_path / 'account', tmp_path / 'daemon'
    (account / 'work').mkdir(parents=True)
    (daemon / '~' / 'work').mkdir(parents=True)
    monkeypatch.setenv('HOME', str(account))
    monkeypatch.setenv('USERPROFILE', str(account))
    monkeypatch.chdir(daemon)
    (account / 'work' / 'notes.txt').write_text('the workspace file')
    (daemon / '~' / 'work' / 'notes.txt').write_text('the attached file')
    async with _messaging(tmp_path, monkeypatch, terminal={'cwd': '~/work'}, multiplex=True) as env:
        conn = env.connect()
        await env.resume(conn)
        outside = await env.attach(conn, path=str(daemon / '~' / 'work' / 'notes.txt'), data_url='')
        assert 'result' in outside and outside['result']['uploaded'], outside
        assert 'the attached file' in await env.turn_text(outside['result']['ref_text'])
        inside = await env.attach(conn, path=str(account / 'work' / 'notes.txt'), data_url='')
        assert 'result' in inside and not inside['result']['uploaded'], inside
        assert 'the workspace file' in await env.turn_text(inside['result']['ref_text'])


@pytest.mark.asyncio
@pytest.mark.platforms('posix')  # ``~user`` of no account raises only where accounts come from the password database
async def test_a_workspace_no_turn_can_resolve_is_refused(tmp_path, monkeypatch):
    async with _messaging(tmp_path, monkeypatch, terminal={'cwd': '~hermes-no-such-account/work'},
                          multiplex=True) as env:
        conn = env.connect()
        await env.resume(conn)
        reply = await env.attach(conn)
        assert reply.get('error', {}).get('message') == 'storage_unavailable', reply
        assert not (env.home / 'attachments').is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize('backend', ['local', 'docker'])
async def test_an_empty_workspace_is_refused(tmp_path, monkeypatch, backend):
    """An empty root resolves to the daemon's own working directory: nothing is staged against it."""
    async with _messaging(tmp_path, monkeypatch, terminal={}) as env:
        conn = env.connect()
        await env.resume(conn)
        monkeypatch.setenv('TERMINAL_ENV', backend)
        monkeypatch.setenv('TERMINAL_CWD', '')
        reply = await env.attach(conn)
        assert reply.get('error', {}).get('message') == 'storage_unavailable', reply
        assert not (env.home / 'attachments').is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize('picked', [False, True], ids=['pasted-bytes', 'picked-file'])
async def test_a_confined_profiles_upload_is_staged_where_its_turn_may_read(tmp_path, monkeypatch, picked):
    """A secondary profile of a multiplexed gateway reads only its own home at the turn. With
    ``attachments.storage: workspace`` and the account home as its workspace, the workspace store
    is ``~/.hermes/attachments``, the root profile's home, which that turn refuses: the copy goes
    to the owner's ``attachments/`` instead."""
    from gateway.session_identity import RoutingIdentity
    account = tmp_path / 'account'
    root = account / '.hermes'
    root.mkdir(parents=True)
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: account))
    monkeypatch.setenv('HOME', str(account))
    monkeypatch.setenv('USERPROFILE', str(account))
    outside = tmp_path / 'picked.txt'
    outside.write_text('the attached file')
    async with _messaging(tmp_path, monkeypatch, terminal={}, gateway_cwd=account, multiplex=True) as env:
        (env.home / 'config.yaml').write_text(json.dumps({'attachments': {'storage': 'workspace'}}))
        conn = env.connect()
        await env.resume(conn)
        # The gateway was launched for the root profile and serves this one beside it.
        monkeypatch.setenv('HERMES_HOME', str(root))
        env.authority.sessions['conversation'].source._identity = RoutingIdentity('default', 'alpha', root, env.home)
        extra = {'path': str(outside), 'data_url': ''} if picked else {
            'name': 'notes.txt', 'data_url': 'data:text/plain;base64,' + base64.b64encode(b'the attached file').decode()}
        reply = await env.attach(conn, **extra)
        assert 'result' in reply and reply['result']['uploaded'], reply
        assert 'the attached file' in await env.turn_text(reply['result']['ref_text'])
        assert Path(reply['result']['path']).parent == env.home / 'attachments'
        # A workspace that holds no other profile's home keeps the store the profile opted into.
        (env.home / 'config.yaml').write_text(json.dumps({
            'terminal': {'cwd': str(env.workspace)}, 'attachments': {'storage': 'workspace'}}))
        reply = await env.attach(conn, **extra)
        assert Path(reply['result']['path']).parent == env.workspace / '.hermes' / 'attachments', reply
        assert 'the attached file' in await env.turn_text(reply['result']['ref_text'])


@pytest.mark.asyncio
@pytest.mark.platforms('posix')  # ``:`` is not a file-name character on Windows
@pytest.mark.parametrize('name', ['notes:1', 'notes:1-2', 'notes!'])
async def test_a_name_that_reads_as_reference_syntax_is_still_the_attached_file(tmp_path, monkeypatch, name):
    """``@file:notes:1`` is line 1 of ``notes`` and ``@file:notes!`` is ``notes`` followed by
    punctuation: a file literally named that way is quoted, or the turn reads its neighbour."""
    async with _messaging(tmp_path, monkeypatch) as env:
        conn = env.connect()
        await env.resume(conn)
        (env.workspace / 'notes').write_text('a different file')
        (env.workspace / name).write_text('the attached file')
        reply = await env.attach(conn, path=str(env.workspace / name), data_url='')
        assert 'result' in reply and reply['result']['path'] == str(env.workspace / name), reply
        text = await env.turn_text(reply['result']['ref_text'])
    assert 'the attached file' in text and 'a different file' not in text
