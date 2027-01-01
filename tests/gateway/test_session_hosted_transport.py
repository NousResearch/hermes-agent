"""Real private owner sockets; no public identity or foreign database access."""
import asyncio
import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from persistence.gateway.hosted_rooms import HostedTaskIdentity



def _server(home):
    from gateway.control_socket import GatewayControlServer
    descriptor = {'runtime_protocol': 1, 'state': 'ready', 'instance_id': 'test',
                  'authority_epoch': 1, 'served_profiles': [{'home': str(home), 'profile_id': str(home)}],
                  'capabilities': ['session-authority-v1'], 'api_origin': 'http://127.0.0.1:1',
                  'supervisor': 'none'}
    return GatewayControlServer(home, verb_handlers={'identify': lambda: descriptor})


def test_authenticated_owner_transport_rechecks_source_and_cold_binding(hosted_owner, tmp_path):
    from gateway.session_hosted_transport import (
        HostedRoomOwnerRPC, install_hosted_transport, check_remote_hosted_admission,
        owner_request,
    )
    from persistence.gateway.hosted_rooms import HostedTaskIdentity
    from gateway.session_authority import admission_row
    from persistence.core.errors import AuthorityRefusal
    authority, loop, _, _ = hosted_owner
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir(mode=0o700)
    target.mkdir(mode=0o700)
    authority.profile_id = str(target)
    source_authority = SimpleNamespace(profile_id=str(source))
    allowed = [True]
    task = HostedTaskIdentity('room', 'task', 'thread', 'turn')
    def attest(selector, operation, params):
        if not allowed[0] or selector != dict(room_id='room', member_id='member', profile='default'):
            raise AuthorityRefusal('permission_denied')
        if operation in {'submit', 'execute'}:
            assert params['task'] == asdict(task)
            assert params['execution_generation'] == 1
            if operation == 'submit' and params['prompt_sha256'] != hashlib.sha256(b'input').hexdigest():
                raise AuthorityRefusal('permission_denied')
        return {'owner': 'room-owner', 'target_home': authority.profile_id, 'prompt': 'input', 'attachments': []}
    servers = [_server(source), _server(target)]
    install_hosted_transport(servers[0], source_authority, loop, attest=attest)
    install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
    for server in servers:
        assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
    try:
        rpc = HostedRoomOwnerRPC(home=target, source_home=source, room_id='room', member_id='member', profile='default')
        coords = dict(profile='default', source='bot_room')
        sid = rpc.create(**coords, title='Group: room')['session_id']
        args = dict(**coords, session_id=sid, prompt='input', task=task, execution_generation=1, on_terminal=lambda r: None)
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            rpc.submit(**args, member_id='other')
        receipt = rpc.submit(**args, member_id='member')
        assert rpc.submit(**args)['admission_id'] == receipt['admission_id']
        rows = [admission_row(r) for r in authority.persistence.admissions.list(session_id=sid, pending_only=False)]
        assert len(rows) == 1
        from gateway.session_contract import SessionRef
        ref = SessionRef(authority.profile_id, sid)
        assert check_remote_hosted_admission(authority, ref, rows[0]) is True
        # Recreate server routing to lose all process-local producer caches.
        install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
        assert check_remote_hosted_admission(authority, ref, rows[0]) is True
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            rpc.submit(**{**args, 'prompt': 'forged'})
        raw = json.dumps({'protocol': 1, 'verb': 'hosted-producer', 'params': {}}).encode()
        assert not json.loads(servers[1].handle_request_line(raw))['ok']
        old_attest = servers[0].private_handlers['hosted-attest']
        def remapped(params, peer):
            return {**old_attest(params, peer), 'target_home': str(tmp_path / 'different')}
        servers[0].private_handlers['hosted-attest'] = remapped
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            rpc.history(**coords, session_id=sid)
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            check_remote_hosted_admission(authority, ref, rows[0])
        servers[0].private_handlers['hosted-attest'] = old_attest
        allowed[0] = False
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            check_remote_hosted_admission(authority, ref, rows[0])
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            rpc.history(**coords, session_id=sid)
        assert rows == [admission_row(r) for r in authority.persistence.admissions.list(session_id=sid, pending_only=False)]
    finally:
        for server in servers:
            asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


@pytest.mark.parametrize('reply', [
    b'{bad\n',
    b'\xff\n',
    b'[]\n',
    b'{"ok": true, "protocol": 1, "id": 1}\n',
], ids=['malformed-json', 'not-utf8', 'not-an-object', 'no-result'])
def test_an_unusable_owner_reply_is_a_refusal(hosted_owner, tmp_path, reply):
    _assert_owner_reply_refused(hosted_owner, tmp_path, reply)


@pytest.mark.platforms("posix")
def test_truncated_owner_reply_at_eof_is_a_refusal(hosted_owner, tmp_path):
    _assert_owner_reply_refused(hosted_owner, tmp_path, b'{"ok": true, "protocol": 1, "resu')


def _assert_owner_reply_refused(hosted_owner, tmp_path, reply):
    from gateway.session_hosted_transport import HostedRoomOwnerRPC
    from persistence.core.errors import AuthorityRefusal
    _, loop, _, _ = hosted_owner
    home = tmp_path / 'owner'
    home.mkdir(mode=0o700)
    server = _server(home)
    answer = server.handle_request_line
    server.handle_request_line = lambda raw, *peer: (
        reply if json.loads(raw)['verb'] == 'hosted-producer' else answer(raw, *peer))
    assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
    try:
        rpc = HostedRoomOwnerRPC(home=home, source_home=home, room_id='room', member_id='member', profile='default')
        with pytest.raises(AuthorityRefusal, match='runtime_draining'):
            rpc.results(profile='default', session_id='sid', source='bot_room')
    finally:
        asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


class _SourceTask:
    """One committed attachment bound to a running task on a real source owner."""

    def __init__(self, tmp_path, monkeypatch, data, *, name='note.txt', mime='text/plain', kind='file',
                 prompt='frozen'):
        import time
        from types import SimpleNamespace
        from gateway.session_hosted_service import CanonicalHostedRoomService
        from gateway import hosted_room_driver as tasks
        from gateway.hosted_rooms import local_authority_gateway_id
        from gateway.hosted_room_attachments import HostedRoomAttachmentStore
        from persistence_assembly import open_persistence, profile_scope
        import gateway.run
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        self.homes = {'other': str(tmp_path / 'profiles' / 'other')}
        monkeypatch.setattr(gateway.run, '_load_gateway_config', lambda: {'hosted_rooms': {'profiles': self.homes}})
        self.db = db = open_persistence(profile_scope(home=tmp_path))
        self.authority = SimpleNamespace(db=db, persistence=storage_handle(tmp_path), profile_id=str(tmp_path), epoch=db.runtime.begin_epoch(instance_id='test'))
        self.service = CanonicalHostedRoomService(self.authority, None)
        self.gateway = local_authority_gateway_id()
        self.service.insert_room(room_id='room', name='Room', owner='alice', members=[
            {'member_id': 'one', 'profile': 'default', 'handle': 'one'},
            {'member_id': 'two', 'profile': 'other', 'handle': 'two'}])
        self.data = data
        self.store = store = HostedRoomAttachmentStore(self.authority.persistence)
        saved = store.put(room_id='room', upload_id='upload', kind=kind, name=name, mime=mime, data=data)
        manifest = [{k: saved[k] for k in ('attachment_id', 'kind', 'name', 'size', 'mime')}]
        store.commit_message(room_id='room', event_id='event', manifest=manifest, recipient_member_ids=['two'])
        self.bound = [{**manifest[0], 'event_id': 'event'}]
        self.identity = HostedTaskIdentity('room', 'task', 'thread', 'turn')
        payload = {'target_profile': 'other', 'target_member_id': 'two', 'source_event_seq': 1,
                   'prompt': prompt, 'attachments': self.bound}
        tasks.admit_task(db, self.identity, placement='profile', payload=payload, clock=time.time)
        lease = tasks.acquire_lease(db, placement='profile', room_id='room', gateway_id=self.gateway, authority_epoch=1,
                                    process_generation='test', ttl_seconds=30, clock=time.time)
        tasks.start_task(db, self.identity, lease, placement='profile', expected_cancel_generation=0, clock=time.time)
        self.task, = tasks.list_tasks(db, placement='profile', room_id='room')
        self.selector = dict(room_id='room', member_id='two', profile='other')
        self.params = dict(task=asdict(self.identity), execution_generation=self.task['execution_generation'],
                           prompt=prompt, attachments=self.bound, _target_home=self.homes['other'])
        self.binding = {'source_home': str(tmp_path), 'target_home': self.homes['other'], 'selector': self.selector}


@pytest.mark.parametrize('prompt_bytes', [41339, 128 * 1024 - 1])
def test_large_cjk_prompt_crosses_owner_sockets_once(hosted_owner, tmp_path, monkeypatch, prompt_bytes):
    """A legal source prompt plus chunked files reaches one fenced target admission."""
    from gateway import session_hosted_transport as transport
    from gateway.session_contract import SessionRef
    from gateway.session_authority import admission_row
    authority, loop, _, _ = hosted_owner
    target = tmp_path / 'profiles' / 'other'
    target.mkdir(parents=True, mode=0o700)
    authority.profile_id = str(target)
    prompt = '中' * (prompt_bytes // 3) + 'x' * (prompt_bytes % 3)
    source = _SourceTask(tmp_path, monkeypatch, b'file bytes' * 80000, prompt=prompt)
    servers = [_server(tmp_path), _server(target)]
    request_sizes = []
    for server in servers:
        real_handle = server.handle_request_line
        def handle(raw, *args, original=real_handle):
            request_sizes.append(len(raw) + 1)
            return original(raw, *args)
        server.handle_request_line = handle
    with source.db:
        transport.install_hosted_transport(servers[0], source.authority, loop, attest=source.service.attest)
        transport.install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
        for server in servers:
            assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
        try:
            rpc = transport.HostedRoomOwnerRPC(home=target, source_home=tmp_path, **source.selector)
            coords = dict(profile='other', source='bot_room')
            sid = rpc.create(**coords, title='Group: room')['session_id']
            args = dict(**coords, session_id=sid, prompt=prompt, task=source.identity,
                        execution_generation=1, attachments=source.bound, on_terminal=None)
            first = rpc.submit(**args)
            assert rpc.submit(**args)['admission_id'] == first['admission_id']
            row, = map(admission_row, authority.persistence.admissions.list(session_id=sid, pending_only=False))
            assert row['payload']['text'][:len(prompt)].encode() == prompt.encode()
            assert row['payload']['text'][len(prompt):].startswith('\n[Shared attachment] file: ')
            assert transport.check_remote_hosted_admission(authority, SessionRef(str(target), sid), row)
            # Even a wire caller supplying both fields cannot replace the source text.
            wire = {k: v for k, v in args.items() if k != 'on_terminal'}
            wire.update(task=asdict(source.identity), prompt='forged',
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            replay = transport.owner_request(target, 'hosted-producer', {
                **rpc.binding, 'operation': 'submit', 'params': wire})
            assert replay['admission_id'] == first['admission_id']
            assert row == admission_row(authority.persistence.admissions.list(session_id=sid, pending_only=False)[0])
            assert max(request_sizes) < 65536
        finally:
            for server in servers:
                asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


def test_prompt_digest_preserves_source_fences_and_legacy_input(tmp_path, monkeypatch):
    from persistence.core.errors import AuthorityRefusal
    source = _SourceTask(tmp_path, monkeypatch, b'file')
    with source.db:
        service, params = source.service, source.params
        legacy = service.attest(source.selector, 'submit', params)
        digest_params = {k: v for k, v in params.items() if k != 'prompt'}
        digest_params['prompt_sha256'] = hashlib.sha256(b'frozen').hexdigest()
        assert service.attest(source.selector, 'submit', digest_params) == legacy
        for bad in ({'prompt_sha256': '0' * 64, 'prompt': 'frozen'},
                    {'prompt_sha256': None, 'prompt': 'frozen'},
                    {'execution_generation': 999}, {'task': {**params['task'], 'task_id': 'other'}},
                    {'attachments': []}):
            with pytest.raises(AuthorityRefusal, match='permission_denied'):
                service.attest(source.selector, 'submit', {**digest_params, **bad})
        room = service._room('room')
        monkeypatch.setattr(service, '_room', lambda _: {**room, 'members': []})
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            service.attest(source.selector, 'submit', digest_params)


def test_source_attestation_binds_bytes_to_task_member_and_current_home(tmp_path, monkeypatch):
    import base64
    from persistence.core.errors import AuthorityRefusal
    from tui_gateway.hosted_room_driver import HostedRoomBinding
    from gateway.session_hosted_transport import _CHUNK_BYTES
    source = _SourceTask(tmp_path, monkeypatch, b'owned source bytes' * 4000)
    with source.db:
        service, data, bound, task, gateway, homes, authority = (
            source.service, source.data, source.bound, source.task, source.gateway, source.homes, source.authority)
        selector, params = source.selector, source.params
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            service.attest(selector, 'submit', {**params, 'attachments': []})
        assert service.attest(selector, 'submit', params)['attachments'] == bound
        chunks = []
        for offset in range(0, len(data), _CHUNK_BYTES):
            result = service.attest(selector, 'attachment', {**params, 'index': 0, 'offset': offset})
            chunks.append(base64.b64decode(result['data_base64']))
        assert b''.join(chunks) == data
        from gateway.session_hosted_transport import install_hosted_transport, _attachment_data
        # The same chunk protocol crosses a real private socket; the target never
        # receives a filesystem path or opens the source database.
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        server = _server(tmp_path)
        install_hosted_transport(server, authority, loop, attest=service.attest)
        assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
        try:
            transport_binding = source.binding
            attested = service.attest(selector, 'submit', params)
            assert _attachment_data(transport_binding, attested, params) == [(bound[0], data)]
        finally:
            asyncio.run_coroutine_threadsafe(server.stop(), loop).result()
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()
        for bad in ({'execution_generation': 999}, {'_target_home': str(tmp_path / 'wrong')},
                    {'attachments': [{**bound[0], 'event_id': 'other'}]}, {'index': 1}, {'offset': -1}):
            with pytest.raises(AuthorityRefusal, match='permission_denied'):
                service.attest(selector, 'attachment', {**params, 'index': 0, 'offset': 0, **bad})
        binding = HostedRoomBinding('room', gateway, 1)
        old_rpc = service._resolve_member_transport(binding, task)
        homes['other'] = str(tmp_path / 'replacement' / 'profiles' / 'other')
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            service.attest(selector, 'history', params)
        assert service._resolve_member_transport(binding, task) is not old_rpc
        homes.clear()
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            service._resolve_member_transport(binding, task)


def test_source_chunk_reads_only_the_requested_slice(tmp_path, monkeypatch):
    """Source cost per chunk is bounded by the chunk, not by the whole blob; the
    target still refuses a blob whose bytes drifted from the attested digest."""
    import base64
    import hashlib
    from gateway import session_hosted_transport as transport
    from persistence.core.errors import AuthorityRefusal
    source = _SourceTask(tmp_path, monkeypatch, bytes(range(256)) * (4 * transport._CHUNK_BYTES // 256 + 1),
                         name='blob.bin', mime='application/octet-stream')
    with source.db:
        service, params = source.service, source.params
        monkeypatch.setattr('persistence.sqlite.gateway.hosted_room_attachments._read_blob',
                            lambda *a, **k: pytest.fail('chunk request read the whole blob'))
        hashed = []
        real_sha256 = hashlib.sha256
        monkeypatch.setattr(hashlib, 'sha256', lambda data=b'': (hashed.append(len(data)), real_sha256(data))[1])
        result = service.attest(source.selector, 'attachment',
                                {**params, 'index': 0, 'offset': transport._CHUNK_BYTES})
        chunk = base64.b64decode(result['data_base64'])
        assert chunk == source.data[transport._CHUNK_BYTES:2 * transport._CHUNK_BYTES]
        assert result['sha256'] == real_sha256(source.data).hexdigest()
        assert sum(hashed) < len(chunk), 'source re-hashed more than the served slice'
        # End-to-end: the target verifies the assembled bytes against the attested digest.
        monkeypatch.setattr(transport, 'owner_request', lambda home, verb, p, **kw: service.attest(
            p['selector'], p['operation'], p['params']))
        attested = service.attest(source.selector, 'submit', params)
        assert transport._attachment_data(source.binding, attested, params) == [(source.bound[0], source.data)]
        blob, = (tmp_path / 'hosted-room-attachments' / 'blobs').iterdir()
        blob.write_bytes(source.data[:-1] + bytes([source.data[-1] ^ 1]))
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            transport._attachment_data(source.binding, attested, params)


def test_attachment_chunks_fill_the_response_line_without_overflowing_it(tmp_path, monkeypatch):
    """Chunks nearly fill the single 512 KiB response line shared by the POSIX socket and
    the Windows pipe, never overflow it even with a long owner subject, and the transfer
    spends round-trips proportional to size / chunk."""
    import math
    from gateway.control_socket import _MAX_RESPONSE_BYTES
    from gateway import session_hosted_transport as transport
    from gateway.session_hosted_transport import _CHUNK_BYTES
    size = 2 * _CHUNK_BYTES + 1
    source = _SourceTask(tmp_path, monkeypatch, bytes(range(256)) * (size // 256 + 1),
                         name='blob.bin', mime='application/octet-stream')
    with source.db:
        service, params = source.service, source.params
        monkeypatch.setattr(service, '_owner', lambda room_id: 'o' * 4096)
        lines = []
        server = _server(tmp_path)
        real_handle = server.handle_request_line
        def handle(raw, *args):
            response = real_handle(raw, *args)
            if b'"hosted-attest"' in raw:
                lines.append(len(response))
            return response
        server.handle_request_line = handle
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        transport.install_hosted_transport(server, source.authority, loop, attest=service.attest)
        assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
        try:
            attested = service.attest(source.selector, 'submit', params)
            assert transport._attachment_data(source.binding, attested, params) == [(source.bound[0], source.data)]
        finally:
            asyncio.run_coroutine_threadsafe(server.stop(), loop).result()
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()
        assert len(lines) == math.ceil(len(source.data) / _CHUNK_BYTES) == 3
        assert max(lines) <= _MAX_RESPONSE_BYTES
        assert max(lines) > _MAX_RESPONSE_BYTES * 3 // 4, 'chunks leave most of the response line unused'


def test_preflight_verifies_by_attested_digest_and_refuses_changed_source_bytes(hosted_owner, tmp_path, monkeypatch):
    """check_remote_hosted_admission proves the durable row still matches the source's
    bound input from source-attested digests, transferring no bytes; a source attachment
    re-pointed at different bytes (same id, name and size) is still refused."""
    from gateway import session_hosted_transport as transport
    from gateway.session_hosted_transport import HostedRoomOwnerRPC, check_remote_hosted_admission
    from gateway.session_contract import SessionRef
    from gateway.session_authority import admission_row
    from persistence.core.errors import AuthorityRefusal
    from persistence_assembly import store_location
    authority, loop, _, _ = hosted_owner
    target_home = tmp_path / 'profiles' / 'other'
    target_home.mkdir(parents=True, mode=0o700)
    authority.profile_id = str(target_home)
    source = _SourceTask(tmp_path, monkeypatch, b'document bytes ' * 20000)
    operations = []
    real_request = transport.owner_request
    def counting_request(home, verb, params, **kwargs):
        operations.append(params.get('operation'))
        return real_request(home, verb, params, **kwargs)
    monkeypatch.setattr(transport, 'owner_request', counting_request)
    servers = [_server(tmp_path), _server(target_home)]
    with source.db:
        transport.install_hosted_transport(servers[0], source.authority, loop, attest=source.service.attest)
        transport.install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
        for server in servers:
            assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
        try:
            rpc = HostedRoomOwnerRPC(home=target_home, source_home=tmp_path, **source.selector)
            coords = dict(profile='other', source='bot_room')
            sid = rpc.create(**coords, title='Group: room')['session_id']
            rpc.submit(**coords, session_id=sid, prompt='frozen', task=source.identity,
                       execution_generation=1, attachments=source.bound, on_terminal=lambda r: None)
            row, = map(admission_row, authority.persistence.admissions.list(session_id=sid, pending_only=False))
            assert 'attachment' in operations
            # Quiesce the driver-side history poller before counting the preflight.
            with rpc._lock:
                rpc.callbacks.clear()
            rpc._monitor.join(5)
            operations.clear()
            ref = SessionRef(authority.profile_id, sid)
            assert check_remote_hosted_admission(authority, ref, row) is True
            assert operations == ['execute'], 'preflight must verify by digest, not re-transfer bytes'
            # Same name and size, different bytes: re-point the committed row at another blob.
            changed = source.store.put(room_id='room', upload_id='upload-2', kind='file', name='note.txt',
                                       mime='text/plain', data=b'DOCUMENT BYTES ' * 20000)
            assert changed['size'] == source.bound[0]['size'] and changed['sha256'] != source.store.read(
                room_id='room', attachment_id=source.bound[0]['attachment_id'], event_id='event',
                recipient_member_id='two').attachment['sha256']
            with closing(sqlite3.connect(store_location(source.db.scope))) as conn, conn:
                conn.execute('UPDATE hosted_room_attachments SET sha256=?, blob_id=(SELECT blob_id FROM '
                             'hosted_room_attachments WHERE attachment_id=?) WHERE attachment_id=?',
                             (changed['sha256'], changed['attachment_id'], source.bound[0]['attachment_id']))
            with pytest.raises(AuthorityRefusal, match='permission_denied'):
                check_remote_hosted_admission(authority, ref, row)
        finally:
            with rpc._lock:
                rpc.callbacks.clear()
            for server in servers:
                asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


def test_preflight_refuses_a_retained_document_corrupted_or_missing_at_the_destination(hosted_owner, tmp_path, monkeypatch):
    """Documents ride in the prompt as content-addressed paths, so execution never re-hashes
    them: the digest-only preflight must itself refuse ``storage_unavailable`` when the
    destination bytes no longer match the source-attested digest (same-size mutation) or
    are gone, still without transferring bytes from the source. Images are unaffected."""
    from gateway import session_hosted_transport as transport
    from gateway.session_hosted_transport import HostedRoomOwnerRPC, check_remote_hosted_admission
    from gateway.session_contract import SessionRef
    from gateway.session_authority import admission_row
    from persistence.core.errors import AuthorityRefusal
    authority, loop, _, _ = hosted_owner
    target_home = tmp_path / 'profiles' / 'other'
    target_home.mkdir(parents=True, mode=0o700)
    authority.profile_id = str(target_home)
    source = _SourceTask(tmp_path, monkeypatch, b'document bytes ' * 2000)
    operations = []
    real_request = transport.owner_request
    def counting_request(home, verb, params, **kwargs):
        operations.append(params.get('operation'))
        return real_request(home, verb, params, **kwargs)
    monkeypatch.setattr(transport, 'owner_request', counting_request)
    servers = [_server(tmp_path), _server(target_home)]
    with source.db:
        transport.install_hosted_transport(servers[0], source.authority, loop, attest=source.service.attest)
        transport.install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
        for server in servers:
            assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
        try:
            rpc = HostedRoomOwnerRPC(home=target_home, source_home=tmp_path, **source.selector)
            coords = dict(profile='other', source='bot_room')
            sid = rpc.create(**coords, title='Group: room')['session_id']
            rpc.submit(**coords, session_id=sid, prompt='frozen', task=source.identity,
                       execution_generation=1, attachments=source.bound, on_terminal=lambda r: None)
            row, = map(admission_row, authority.persistence.admissions.list(session_id=sid, pending_only=False))
            with rpc._lock:
                rpc.callbacks.clear()
            rpc._monitor.join(5)
            ref = SessionRef(authority.profile_id, sid)
            assert check_remote_hosted_admission(authority, ref, row) is True
            from pathlib import Path
            retained = Path(row['payload']['text'].split('[Shared attachment] file: ')[1].strip())
            assert retained.read_bytes() == source.data
            operations.clear()
            retained.write_bytes(bytes([source.data[0] ^ 1]) + source.data[1:])
            with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
                check_remote_hosted_admission(authority, ref, row)
            retained.unlink()
            with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
                check_remote_hosted_admission(authority, ref, row)
            assert operations == ['execute', 'execute'], 'destination verification must not re-transfer bytes'
            assert row == admission_row(authority.persistence.admissions.list(session_id=sid, pending_only=False)[0])
        finally:
            with rpc._lock:
                rpc.callbacks.clear()
            for server in servers:
                asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


def test_room_approval_skips_ref_less_owner_transport(tmp_path):
    """A cross-profile owner transport gets its ref only after create/resume; approval routing must skip it."""
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from gateway.session_hosted_transport import HostedRoomOwnerRPC
    from persistence.core.errors import AuthorityRefusal
    ref_less = HostedRoomOwnerRPC(home=tmp_path, source_home=tmp_path, room_id='room', member_id='a', profile='other')
    target = SimpleNamespace(ref=SimpleNamespace(session_id='sid'), approve=lambda **kw: {'status': 'resolved', **kw})
    service = SimpleNamespace(member_rpcs={'a': ref_less, 'b': target})
    approve = CanonicalHostedRoomService.approve
    assert approve(service, session_id='sid', request_id='r', choice='once')['status'] == 'resolved'
    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        approve(service, session_id='unknown', request_id='r', choice='once')


def test_a_new_member_session_waits_until_what_a_rename_left_is_moved(hosted_owner, tmp_path, monkeypatch):
    """A member's session made before its store is repaired would replace the one the member has. The refusal is
    proof that nothing was sent, so the driver puts the turn back in the queue instead of failing it."""
    from gateway import session_hosted_service
    from gateway.session_hosted_transport import HostedRoomOwnerRPC, install_hosted_transport
    from tui_gateway.hosted_room_driver import MemberMovingError
    authority, loop, _, _ = hosted_owner
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir(mode=0o700)
    target.mkdir(mode=0o700)
    authority.profile_id = str(target)
    servers = [_server(source), _server(target)]
    install_hosted_transport(servers[0], SimpleNamespace(profile_id=str(source)), loop, attest=lambda *a: {
        'owner': 'room-owner', 'target_home': authority.profile_id})
    install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
    for server in servers:
        assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
    works = [False, True]
    monkeypatch.setattr(session_hosted_service, '_repair_group_seats', lambda authority: works.pop(0))
    service = object.__new__(session_hosted_service.CanonicalHostedRoomService)
    service.authority, service.seats_owed = authority, True
    rpc = HostedRoomOwnerRPC(home=target, source_home=source, room_id='room', member_id='member', profile='default')
    coords = dict(profile='default', source='bot_room', title='Group: room')
    try:
        for ready in (None, service, service):  # not ready yet, a retry that fails, one that works
            authority.hosted_room_service = ready
            with pytest.raises(MemberMovingError, match='runtime_draining'):
                rpc.create(**coords)
            assert authority.persistence.hosted_rooms.owned_rooms() == frozenset()
        assert works == [] and not service.seats_owed
        assert rpc.create(**coords)['session_id']
    finally:
        for server in servers:
            asyncio.run_coroutine_threadsafe(server.stop(), loop).result()
