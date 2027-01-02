"""Non-canonical image.attach_bytes -> plain prompt.submit queueing on the gateway authority."""
import asyncio
import base64
import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.session_authorities import SessionAuthorities
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_ingress_media import _ATTACHMENT_LIMIT
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nL8AAAAASUVORK5CYII=')
# 2x1, 24-bit: a red pixel, then a blue one.
BMP = (b'BM' + struct.pack('<IHHI', 62, 0, 0, 54) + struct.pack('<IiiHHIIiiII', 40, 2, 1, 1, 24, 0, 8, 0, 0, 0, 0)
       + b'\x00\x00\xff\xff\x00\x00\x00\x00')
GIF = base64.b64decode('R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7')


def _make_authority(home, db, monkeypatch, *, runner=None, session_id='s', source='gui'):
    seed_session(db, session_id, source)
    authority = SessionAuthority(
        runner or SimpleNamespace(_draining=False),
        profile_id=str(home),
        instance_id='current',
        epoch=db.runtime.begin_epoch(instance_id='current'),
        persistence=storage_handle(home),
    )
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    return authority


def _attach_connection(authority, *, user_id='owner', session_id='s', sub_id='viewer-1', extra_identity=None):
    identity = {'user_id': user_id, **(extra_identity or {})}
    conn = AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), identity)
    live = authority.sessions.get(session_id)
    if live is None:
        live = authority.sessions[session_id] = LiveSession(
            SimpleNamespace(platform=Platform.LOCAL, user_id=conn.actor.subject), 'route',
        )
    conn.subscriptions[session_id] = sub_id
    live.subscribers[sub_id] = conn.actor
    return conn


def _admission_payload(db, request_id):
    with raw_holder(db)._read_ctx() as conn:
        row = conn.execute(
            'SELECT payload_json FROM session_admissions WHERE request_id=?', (request_id,),
        ).fetchone()
    assert row is not None, f'no admission found for request_id={request_id!r}'
    return json.loads(row[0])


async def _upload(conn, data=PNG, filename='shot.png', session_id='s', **extra):
    params = {
        'session_id': session_id,
        'content_base64': base64.b64encode(data).decode(),
        'filename': filename,
        **extra,
    }
    return await conn.dispatch({'id': 1, 'method': 'image.attach_bytes', 'params': params})


async def _submit(conn, submission_id, text='Describe image', session_id='s', **extra):
    params = {'session_id': session_id, 'submission_id': submission_id, 'text': text, **extra}
    return await conn.dispatch({'id': 2, 'method': 'prompt.submit', 'params': params})


@pytest.mark.asyncio
async def test_plain_submit_consumes_staged_images_once(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        uploaded = await _upload(owner, PNG, 'shot.png')
        assert 'result' in uploaded, uploaded
        staged_path = Path(uploaded['result']['path'])
        assert staged_path.read_bytes() == PNG

        first = await _submit(owner, 'plain-1', 'Look at this')
        assert 'result' in first, first
        payload = _admission_payload(db, 'plain-1')
        assert 'attachments_v1' in payload, payload
        assert payload['attachments_v1']['media_types'] == ['image/png']
        retained = Path(payload['attachments_v1']['media'][0]['path'])
        staged_path.write_bytes(b'mutated after admission')
        assert retained.read_bytes() == PNG

        second = await _submit(owner, 'plain-2', 'Follow up without upload')
        assert 'result' in second, second
        payload_second = _admission_payload(db, 'plain-2')
        assert 'attachments_v1' not in payload_second, payload_second

        await owner.close()


@pytest.mark.asyncio
async def test_explicit_attachments_not_duplicated_and_clears_staged_queue(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        first_upload = await _upload(owner, PNG, 'kept.png')
        second_upload = await _upload(owner, GIF, 'removed.gif')
        assert 'result' in first_upload and 'result' in second_upload
        kept_path = first_upload['result']['path']

        submitted = await _submit(
            owner,
            'canon-1',
            'Only first image',
            attachments=[{'path': kept_path, 'mime': 'image/png'}],
        )
        assert 'result' in submitted, submitted
        payload = _admission_payload(db, 'canon-1')
        assert payload['attachments_v1']['media_types'] == ['image/png']
        assert len(payload['attachments_v1']['media']) == 1
        assert Path(payload['attachments_v1']['media'][0]['path']).read_bytes() == PNG

        # The omitted second upload must not ghost onto a subsequent plain submit.
        next_submit = await _submit(owner, 'canon-2', 'Text only turn')
        assert 'result' in next_submit, next_submit
        next_payload = _admission_payload(db, 'canon-2')
        assert 'attachments_v1' not in next_payload, next_payload

        await owner.close()


@pytest.mark.asyncio
async def test_retry_after_submit_failure_preserves_staged_images(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        uploaded = await _upload(owner, PNG, 'retry.png')
        assert 'result' in uploaded, uploaded

        real_submit = authority.submit
        attempts = 0

        async def flaky_submit(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise AuthorityRefusal('session_busy')
            return await real_submit(*args, **kwargs)

        monkeypatch.setattr(authority, 'submit', flaky_submit)

        failed = await _submit(owner, 'retry-1', 'Try once')
        assert failed['error']['message'] == 'session_busy', failed

        retried = await _submit(owner, 'retry-1', 'Try once')
        assert 'result' in retried, retried
        payload = _admission_payload(db, 'retry-1')
        assert payload['attachments_v1']['media_types'] == ['image/png']
        assert Path(payload['attachments_v1']['media'][0]['path']).read_bytes() == PNG

        after = await _submit(owner, 'retry-2', 'Next turn')
        assert 'result' in after, after
        assert 'attachments_v1' not in _admission_payload(db, 'retry-2')

        await owner.close()


@pytest.mark.asyncio
async def test_detach_and_close_clear_staged_images_and_peer_isolation(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        conn_a = _attach_connection(authority, user_id='owner', sub_id='sub-a')
        conn_b = _attach_connection(authority, user_id='owner', sub_id='sub-b')

        uploaded = await _upload(conn_a, PNG, 'mine.png')
        assert 'result' in uploaded, uploaded

        # Another connection on the same session must not steal conn_a's staged images.
        peer_submit = await _submit(conn_b, 'peer-1', 'Peer text only')
        assert 'result' in peer_submit, peer_submit
        assert 'attachments_v1' not in _admission_payload(db, 'peer-1')

        # Detaching conn_a clears its staged images for that session.
        detached = await conn_a.dispatch({
            'id': 3,
            'method': 'session.detach',
            'params': {'session_id': 's', 'subscription_id': 'sub-a'},
        })
        assert detached.get('result', {}).get('detached') is True, detached

        # Re-subscribing conn_a does not resurrect the cleared staged image.
        conn_a.subscriptions['s'] = 'sub-a-2'
        authority.sessions['s'].subscribers['sub-a-2'] = conn_a.actor
        after_detach = await _submit(conn_a, 'after-detach', 'Fresh turn')
        assert 'result' in after_detach, after_detach
        assert 'attachments_v1' not in _admission_payload(db, 'after-detach')

        # Closing a connection clears all remaining staged images.
        uploaded_again = await _upload(conn_a, GIF, 'before-close.gif')
        assert 'result' in uploaded_again, uploaded_again
        assert conn_a.staged_images.get('s')
        await conn_a.close()
        assert not conn_a.staged_images

        await conn_b.close()


@pytest.mark.asyncio
async def test_attach_bytes_enforces_attachment_limit(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        for idx in range(1, _ATTACHMENT_LIMIT + 1):
            reply = await _upload(owner, PNG, f'img-{idx}.png')
            assert 'result' in reply, reply
            assert reply['result']['count'] == idx

        before = sorted((home / 'cache/images').iterdir())
        assert len(before) == _ATTACHMENT_LIMIT

        overflow = await _upload(owner, PNG, 'overflow.png')
        assert overflow['error']['message'] == 'invalid_params', overflow
        assert sorted((home / 'cache/images').iterdir()) == before

        submitted = await _submit(owner, 'batch-10', 'All ten')
        assert 'result' in submitted, submitted
        payload = _admission_payload(db, 'batch-10')
        assert len(payload['attachments_v1']['media']) == _ATTACHMENT_LIMIT

        fresh = await _upload(owner, GIF, 'after-submit.gif')
        assert 'result' in fresh, fresh
        assert fresh['result']['count'] == 1

        await owner.close()


@pytest.mark.asyncio
async def test_replace_queued_does_not_attach_or_consume_staged_images(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        queued = await _submit(owner, 'queued-1', 'Original queued text')
        assert 'result' in queued, queued
        old_admission_id = queued['result']['admission_id']

        uploaded = await _upload(owner, PNG, 'composer.png')
        assert 'result' in uploaded, uploaded

        replaced = await owner.dispatch({
            'id': 4,
            'method': 'prompt.replace_queued',
            'params': {
                'session_id': 's',
                'admission_id': old_admission_id,
                'submission_id': 'queued-1-edit',
                'text': 'Edited queued text',
            },
        })
        assert 'result' in replaced, replaced
        assert 'attachments_v1' not in _admission_payload(db, 'queued-1-edit')

        # The staged image remains intact for the next plain prompt.submit.
        next_turn = await _submit(owner, 'next-with-img', 'Send staged image')
        assert 'result' in next_turn, next_turn
        payload = _admission_payload(db, 'next-with-img')
        assert payload['attachments_v1']['media_types'] == ['image/png']
        assert Path(payload['attachments_v1']['media'][0]['path']).read_bytes() == PNG

        await owner.close()


@pytest.mark.asyncio
async def test_sibling_profile_staged_images_stay_profile_scoped(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    ops_home = root / 'profiles' / 'ops'
    root.mkdir()
    ops_home.mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setattr('hermes_constants.get_default_hermes_root', lambda: root)

    with open_persistence(profile_scope(home=root)) as root_db, open_persistence(profile_scope(home=ops_home)) as ops_db:
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=True))
        primary_auth = _make_authority(root, root_db, monkeypatch, runner=runner)
        ops_auth = _make_authority(ops_home, ops_db, monkeypatch, runner=runner)
        registry = SessionAuthorities(root, multiplexed=True)
        registry.add(root, primary_auth, name='default')
        registry.add(ops_home, ops_auth, name='ops')
        runner.session_authorities = registry

        primary = _attach_connection(primary_auth, extra_identity={'profile_scope': 'host'})
        # Trigger sibling connection creation and subscribe session 's' on the ops sibling.
        ops_conn = primary._sibling_for('ops')
        assert ops_conn is not None
        ops_live = ops_auth.sessions['s'] = LiveSession(
            SimpleNamespace(platform=Platform.LOCAL, user_id=ops_conn.actor.subject), 'route',
        )
        ops_conn.subscriptions['s'] = 'ops-viewer'
        ops_live.subscribers['ops-viewer'] = ops_conn.actor

        uploaded = await _upload(primary, PNG, 'ops.png', profile='ops')
        assert 'result' in uploaded, uploaded
        assert Path(uploaded['result']['path']).parent == ops_home / 'cache/images'

        # Submitting on primary must not pick up ops's staged image.
        primary_submit = await _submit(primary, 'root-1', 'Primary plain text')
        assert 'result' in primary_submit, primary_submit
        assert 'attachments_v1' not in _admission_payload(root_db, 'root-1')

        # Submitting on ops consumes ops's staged image into ops's state.db.
        ops_submit = await _submit(primary, 'ops-1', 'Ops plain text', profile='ops')
        assert 'result' in ops_submit, ops_submit
        ops_payload = _admission_payload(ops_db, 'ops-1')
        assert ops_payload['attachments_v1']['media_types'] == ['image/png']
        assert Path(ops_payload['attachments_v1']['media'][0]['path']).read_bytes() == PNG

        # Stage another image on ops and ensure primary.close() clears sibling staged images too.
        uploaded_2 = await _upload(primary, GIF, 'ops2.gif', profile='ops')
        assert 'result' in uploaded_2, uploaded_2
        assert ops_conn.staged_images.get('s')
        await primary.close()
        assert not ops_conn.staged_images


@pytest.mark.asyncio
async def test_populated_legacy_image_cache_stages_where_admission_looks(tmp_path, monkeypatch):
    """#165780: a populated legacy ``image_cache/`` must not split staging from admission."""
    root, ops_home = tmp_path / 'root', tmp_path / 'root' / 'profiles' / 'ops'
    for home in (root, ops_home):
        (home / 'image_cache').mkdir(parents=True)
        (home / 'image_cache' / 'old.png').write_bytes(PNG)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setattr('hermes_constants.get_default_hermes_root', lambda: root)
    with open_persistence(profile_scope(home=root)) as root_db, open_persistence(profile_scope(home=ops_home)) as ops_db:
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=True))
        primary_auth = _make_authority(root, root_db, monkeypatch, runner=runner)
        ops_auth = _make_authority(ops_home, ops_db, monkeypatch, runner=runner)
        runner.session_authorities = registry = SessionAuthorities(root, multiplexed=True)
        registry.add(root, primary_auth, name='default')
        registry.add(ops_home, ops_auth, name='ops')
        primary = _attach_connection(primary_auth, extra_identity={'profile_scope': 'host'})
        ops_conn = primary._sibling_for('ops')
        ops_auth.sessions['s'] = LiveSession(SimpleNamespace(platform=Platform.LOCAL, user_id=ops_conn.actor.subject), 'route')
        ops_conn.subscriptions['s'] = 'ops-viewer'
        ops_auth.sessions['s'].subscribers['ops-viewer'] = ops_conn.actor
        for home, db, extra in ((root, root_db, {}), (ops_home, ops_db, {'profile': 'ops'})):
            uploaded = await _upload(primary, PNG, 'shot.png', **extra)
            submitted = await _submit(primary, f'legacy-{home.name}', **extra)
            assert 'result' in submitted, submitted
            assert Path(uploaded['result']['path']).parent == home / 'image_cache', uploaded
            assert _admission_payload(db, f'legacy-{home.name}')['attachments_v1']['media_types'] == ['image/png']
        await primary.close()


@pytest.mark.asyncio
async def test_canonical_clients_never_auto_attach_deleted_staged_images(tmp_path, monkeypatch):
    """TUI (runtime.describe) and desktop/webapp/tui clients manage attachments explicitly."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)

        # Case 1: TUI negotiates runtime.describe, pastes an image, deletes the chip, sends text only.
        tui = _attach_connection(authority, sub_id='tui-viewer')
        described = await tui.dispatch({'id': 1, 'method': 'runtime.describe', 'params': {}})
        assert 'result' in described, described
        uploaded = await _upload(tui, PNG, 'deleted-paste.png')
        assert 'result' in uploaded, uploaded
        assert not tui.staged_images.get('s')
        sent = await _submit(tui, 'tui-text-only', 'Plain text after deleting image')
        assert 'result' in sent, sent
        assert 'attachments_v1' not in _admission_payload(db, 'tui-text-only')

        # Explicit attachments still work unchanged on canonical connections.
        explicit = await _submit(
            tui, 'tui-explicit', 'Explicit image',
            attachments=[{'path': uploaded['result']['path'], 'mime': uploaded['result']['mime']}],
        )
        assert 'result' in explicit, explicit
        assert _admission_payload(db, 'tui-explicit')['attachments_v1']['media_types'] == ['image/png']
        await tui.close()

        # Case 2: Desktop / Webapp client label via client.capabilities never auto-attaches.
        desktop = _attach_connection(authority, sub_id='desktop-viewer')
        desktop.transport.client_identity = {'kind': 'desktop', 'name': 'hermes-desktop'}
        up_desktop = await _upload(desktop, PNG, 'desktop-deleted.png')
        assert 'result' in up_desktop, up_desktop
        sent_desktop = await _submit(desktop, 'desktop-text-only', 'Text only')
        assert 'result' in sent_desktop, sent_desktop
        assert 'attachments_v1' not in _admission_payload(db, 'desktop-text-only')
        await desktop.close()

        # Case 3: Mobile / unlabeled clients still auto-attach on plain prompt.submit.
        mobile = _attach_connection(authority, sub_id='mobile-viewer')
        mobile.transport.client_identity = {'kind': 'mobile', 'name': 'hermes-mobile-ios'}
        up_mobile = await _upload(mobile, PNG, 'mobile.png')
        assert 'result' in up_mobile, up_mobile
        sent_mobile = await _submit(mobile, 'mobile-plain', 'Describe this photo')
        assert 'result' in sent_mobile, sent_mobile
        assert _admission_payload(db, 'mobile-plain')['attachments_v1']['media_types'] == ['image/png']
        await mobile.close()


@pytest.mark.asyncio
async def test_upload_during_in_flight_plain_submit_is_kept_for_next_submit(tmp_path, monkeypatch):
    """An image staged while a plain submit awaits authority.submit is not discarded."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        first_img = await _upload(owner, PNG, 'first.png')
        assert 'result' in first_img, first_img

        real_submit = authority.submit
        entered = asyncio.Event()
        release = asyncio.Event()

        async def gated_submit(*args, **kwargs):
            entered.set()
            await release.wait()
            return await real_submit(*args, **kwargs)

        monkeypatch.setattr(authority, 'submit', gated_submit)
        in_flight = asyncio.create_task(_submit(owner, 'turn-1', 'First turn'))
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        # Stage a second image while turn-1 is still awaiting authority.submit.
        second_img = await _upload(owner, GIF, 'second.gif')
        assert 'result' in second_img, second_img
        release.set()
        r1 = await asyncio.wait_for(in_flight, timeout=2.0)
        assert 'result' in r1, r1
        assert _admission_payload(db, 'turn-1')['attachments_v1']['media_types'] == ['image/png']

        monkeypatch.setattr(authority, 'submit', real_submit)
        r2 = await _submit(owner, 'turn-2', 'Second turn')
        assert 'result' in r2, r2
        assert _admission_payload(db, 'turn-2')['attachments_v1']['media_types'] == ['image/gif']
        await owner.close()


@pytest.mark.asyncio
async def test_same_connection_retry_of_plain_submit_reuses_admitted_staged_images(tmp_path, monkeypatch):
    """Retrying a plain prompt.submit with the same submission_id on the same socket returns the receipt."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        uploaded = await _upload(owner, PNG, 'retry.png')
        assert 'result' in uploaded, uploaded

        first = await _submit(owner, 'same-sub-id', 'Lost ACK turn')
        assert 'result' in first, first
        retry = await _submit(owner, 'same-sub-id', 'Lost ACK turn')
        assert 'result' in retry, retry
        assert retry['result']['admission_id'] == first['result']['admission_id']
        await owner.close()


@pytest.mark.asyncio
async def test_retry_of_imageless_plain_submit_ignores_later_upload(tmp_path, monkeypatch):
    """An upload between an imageless plain send and its retry stays staged for the next turn."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        authority = _make_authority(home, db, monkeypatch)
        owner = _attach_connection(authority)

        first = await _submit(owner, 'plain-1', 'Text only turn')
        assert 'result' in first, first
        assert 'attachments_v1' not in _admission_payload(db, 'plain-1')

        uploaded = await _upload(owner, PNG, 'later.png')
        assert 'result' in uploaded, uploaded

        retry = await _submit(owner, 'plain-1', 'Text only turn')
        assert 'result' in retry, retry
        assert retry['result']['admission_id'] == first['result']['admission_id']
        assert owner.staged_images.get('s')

        after = await _submit(owner, 'plain-2', 'Now with the image')
        assert 'result' in after, after
        payload = _admission_payload(db, 'plain-2')
        assert payload['attachments_v1']['media_types'] == ['image/png']
        assert Path(payload['attachments_v1']['media'][0]['path']).read_bytes() == PNG
        await owner.close()


def _assert_bmp_admitted_as_png(admitted):
    from PIL import Image
    assert admitted['media_types'] == ['image/png']
    with Image.open(io.BytesIO(Path(admitted['media'][0]['path']).read_bytes())) as image:
        assert image.format == 'PNG'
        assert [image.convert('RGB').getpixel((x, 0)) for x in (0, 1)] == [(255, 0, 0), (0, 0, 255)]


@pytest.mark.asyncio
@pytest.mark.parametrize('filename', ['photo.bmp', 'PHOTO.BMP', ''])
async def test_bmp_upload_is_staged_as_png_and_admitted(tmp_path, monkeypatch, filename):
    """The desktop picker offers BMP, which no provider is sure to accept: it is staged as PNG with the same pixels."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        conn = _attach_connection(_make_authority(tmp_path, db, monkeypatch))
        uploaded = await _upload(conn, data=BMP, filename=filename)
        assert 'result' in uploaded, uploaded
        staged = Path(uploaded['result']['path'])
        assert (staged.suffix, uploaded['result']['mime']) == ('.png', 'image/png')
        assert uploaded['result']['bytes'] == staged.stat().st_size
        submitted = await _submit(conn, 'bmp-turn')
        assert 'result' in submitted, submitted
        admitted = _admission_payload(db, 'bmp-turn')['attachments_v1']
        _assert_bmp_admitted_as_png(admitted)
        await conn.close()


@pytest.fixture
def http_upload(tmp_path, monkeypatch):
    """POST /api/chat/image-upload, where Desktop stages images for a gateway that owns its queue."""
    from fastapi.testclient import TestClient
    from hermes_cli import web_server
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(web_server, '_SESSION_TOKEN', 'test-token')
    for name, value in {'auth_required': False, 'bound_host': '127.0.0.1', 'ui_surface': 'webapp'}.items():
        monkeypatch.setattr(web_server.app.state, name, value, raising=False)
    client = TestClient(web_server.app, base_url='http://127.0.0.1', headers={'X-Hermes-Session-Token': 'test-token'})

    def upload(data):
        encoded = base64.b64encode(data).decode()
        return client.post('/api/chat/image-upload',
                           json={'data_url': f'data:image/bmp;base64,{encoded}', 'filename': 'photo.bmp'})
    return upload


@pytest.mark.asyncio
async def test_desktop_http_bmp_upload_is_admitted_as_png(tmp_path, monkeypatch, http_upload):
    """Desktop's own route: the HTTP receipt's path and mime go straight into prompt.submit attachments."""
    response = await asyncio.to_thread(http_upload, BMP)
    assert response.status_code == 200, response.text
    receipt = response.json()
    with open_persistence(profile_scope(home=tmp_path)) as db:
        conn = _attach_connection(_make_authority(tmp_path, db, monkeypatch))
        submitted = await _submit(conn, 'bmp-turn', attachments=[{'path': receipt['path'], 'mime': receipt['mime_type']}])
        assert 'result' in submitted, submitted
        _assert_bmp_admitted_as_png(_admission_payload(db, 'bmp-turn')['attachments_v1'])
        await conn.close()


def test_desktop_http_upload_refuses_an_undecodable_bmp(tmp_path, http_upload):
    response = http_upload(b'BM' + b'not a bitmap')
    assert response.status_code == 400
    assert 'PNG or JPEG' in response.json()['detail']
    assert not [path for path in tmp_path.rglob('*photo*')]
