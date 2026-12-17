"""Authority ``media.stage``: a gateway-readable host clip is copied into the owner's image staging.

The local Desktop names the file instead of base64-uploading it, so no 64 MiB inline cap applies;
the staged copy must still sit where ``admit_attachments`` accepts prompt ``attachments``.
"""
import io
import os
import wave
from pathlib import Path

import pytest

from hermes_cli.web_upload_limit import CHAT_MEDIA_MAX_BYTES
from persistence_assembly import open_persistence, profile_scope
from tests.gateway.test_session_images_queue import _admission_payload, _attach_connection, _make_authority, _submit


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\0\0' * 800)
    return buf.getvalue()


async def _stage(conn, path):
    return await conn.dispatch({'id': 1, 'method': 'media.stage', 'params': {'session_id': 's', 'path': str(path)}})


@pytest.fixture
def owner_home(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    return home


@pytest.mark.asyncio
async def test_a_clip_over_the_upload_cap_stages_into_the_admitted_image_cache(owner_home, tmp_path, monkeypatch):
    source = tmp_path / 'Desktop' / 'Hogwarts3D.wav'
    source.parent.mkdir()
    head = _wav()
    with source.open('wb') as out:
        out.write(head)
        out.truncate(CHAT_MEDIA_MAX_BYTES + 1024 * 1024)  # sparse tail: over the HTTP upload cap
    size = source.stat().st_size
    with open_persistence(profile_scope(home=owner_home)) as db:
        owner = _attach_connection(_make_authority(owner_home, db, monkeypatch))

        reply = await _stage(owner, source)

        result = reply['result']
        assert result['attached'] is True and result['kind'] == 'audio' and result['mime'] == 'audio/wav', reply
        staged = Path(result['path'])
        assert result['bytes'] == size == staged.stat().st_size > CHAT_MEDIA_MAX_BYTES
        assert staged.read_bytes()[:len(head)] == head
        from gateway.platforms.base import get_image_cache_dir
        assert staged.resolve().parent == get_image_cache_dir().resolve()
        assert source.exists()  # copied, never moved

        from gateway.session_ingress_media import admit_attachments
        admitted = admit_attachments([{'path': str(staged), 'mime': result['mime']}])
        assert admitted['attachments_v1']['media_types'] == ['audio/wav']
        assert admitted['attachments_v1']['media'][0]['size'] == size

        assert 'result' in await _submit(owner, 'clip-big', 'What is this?')
        assert _admission_payload(db, 'clip-big')['attachments_v1']['media_types'] == ['audio/wav']
        await owner.close()


@pytest.mark.asyncio
async def test_a_clip_over_the_admission_cap_is_refused_by_name_before_copying(owner_home, tmp_path, monkeypatch):
    """prompt.submit admission bounds a turn by gateway.max_inbound_media_bytes; refuse at staging, with
    the reason, instead of copying the clip only for admission to refuse it as a bare invalid_params."""
    from gateway.platforms import base
    monkeypatch.setattr(base, 'get_inbound_media_max_bytes', lambda: 1024 * 1024)
    source = tmp_path / 'big.wav'
    with source.open('wb') as out:
        out.write(_wav())
        out.truncate(3 * 1024 * 1024)
    with open_persistence(profile_scope(home=owner_home)) as db:
        owner = _attach_connection(_make_authority(owner_home, db, monkeypatch))

        reply = await _stage(owner, source)

        data = reply['error']['data']
        assert data['reason'] == 'invalid_params' and data['field'] == 'path', reply
        assert 'gateway.max_inbound_media_bytes' in data['detail'] and '3 MiB' in data['detail'], reply
        assert not list(base.get_image_cache_dir().glob('clip_*'))
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('name,body', [('notes.txt', b'hello'), ('clip', b'no extension')])
async def test_a_non_media_path_is_refused_without_staging(owner_home, tmp_path, monkeypatch, name, body):
    source = tmp_path / name
    source.write_bytes(body)
    with open_persistence(profile_scope(home=owner_home)) as db:
        owner = _attach_connection(_make_authority(owner_home, db, monkeypatch))

        reply = await _stage(owner, source)

        assert reply['error']['data']['reason'] == 'invalid_params', reply
        assert not owner.staged_images.get('s')
        from gateway.platforms.base import get_image_cache_dir
        assert not list(get_image_cache_dir().glob('clip_*'))
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('raw', ['missing.wav', 'relative/clip.wav', ''])
async def test_a_missing_or_relative_path_is_refused(owner_home, tmp_path, monkeypatch, raw):
    path = str(tmp_path / raw) if raw == 'missing.wav' else raw
    with open_persistence(profile_scope(home=owner_home)) as db:
        owner = _attach_connection(_make_authority(owner_home, db, monkeypatch))

        reply = await _stage(owner, path)

        assert reply['error']['data']['reason'] == 'invalid_params', reply
        assert not owner.staged_images.get('s')
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='root reads a 000 file')
async def test_an_unreadable_source_is_permission_denied_on_path(owner_home, tmp_path, monkeypatch):
    """The refusal the Desktop answers by uploading the bytes itself (macOS TCC on ~/Desktop)."""
    source = tmp_path / 'locked.mp4'
    source.write_bytes(b'\0' * 64)
    source.chmod(0)
    try:
        with open_persistence(profile_scope(home=owner_home)) as db:
            owner = _attach_connection(_make_authority(owner_home, db, monkeypatch))

            reply = await _stage(owner, source)

            assert reply['error']['message'] == 'permission_denied', reply
            assert reply['error']['data']['reason'] == 'permission_denied'
            assert reply['error']['data']['field'] == 'path'
            from gateway.platforms.base import get_image_cache_dir
            assert not list(get_image_cache_dir().glob('clip_*'))
            await owner.close()
    finally:
        source.chmod(0o600)


@pytest.mark.asyncio
async def test_bytes_fields_are_not_accepted(owner_home, tmp_path, monkeypatch):
    source = tmp_path / 'a.wav'
    source.write_bytes(_wav())
    with open_persistence(profile_scope(home=owner_home)) as db:
        owner = _attach_connection(_make_authority(owner_home, db, monkeypatch))

        reply = await owner.dispatch({'id': 1, 'method': 'media.stage', 'params': {
            'session_id': 's', 'path': str(source), 'content_base64': 'AAAA'}})

        assert 'error' in reply, reply
        await owner.close()
