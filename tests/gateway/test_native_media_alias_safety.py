"""Shared publication and physical alias custody without executing a turn."""
import os
from pathlib import Path

import pytest

from gateway import session_ingress_media as media
from persistence.core.errors import AuthorityRefusal
from tests.gateway.fixtures.storage_handles import close_storage_handles
from tests.gateway.test_native_media_budget import _authority, _staged, _submit


@pytest.mark.parametrize('reuse', ['captured', 'admitted'])
def test_rejected_batch_keeps_an_alias_another_capture_reused(tmp_path, monkeypatch, reuse):
    from gateway.platforms import base
    db, owner = _authority(tmp_path, monkeypatch)
    with db:
        monkeypatch.setattr(base, 'get_inbound_media_max_bytes', lambda: 3072)
        paths = [Path(_staged(tmp_path, name, 2048)['path']) for name in ('shared.png', 'excess.png')]
        capture_one = media._capture_file
        reused = []
        inside = False

        def other_capture(path, *args):
            nonlocal inside
            capture_one(path, *args)
            if path != paths[0] or inside:
                return
            inside = True
            reused.extend(media.capture_native_media(paths[:1]))
            if reuse == 'admitted':
                db.admissions.admit(epoch=owner.epoch, principal_id='other', session_id='s',
                    request_id='other', payload={'text': 'other', 'native_text_v1': {'media': reused}})

        monkeypatch.setattr(media, '_capture_file', other_capture)
        with pytest.raises(AuthorityRefusal, match='invalid_params'):
            media.capture_native_media(paths)
        assert Path(media.restore_native_media(reused)[0]).stat().st_size == 2048
        assert not list(media._media_root().glob('.capture-*'))


@pytest.mark.asyncio
@pytest.mark.parametrize('alias', ['same', 'case', 'hardlink', 'distinct', 'missing-holder'])
async def test_physical_holders_and_uncertain_stat_deny_collection(tmp_path, monkeypatch, alias):
    db, owner = _authority(tmp_path, monkeypatch)
    with db:
        first = _staged(tmp_path, 'shared.png', 2048)
        name = {'same': 'shared.png', 'case': 'SHARED.png', 'hardlink': 'linked.png',
            'distinct': 'other.png', 'missing-holder': 'missing.png'}[alias]
        second = _staged(tmp_path, name, 2048)
        receipt = await _submit(owner, 'first', [first])
        first_ref = db.admissions.get(admission_id=receipt.admission_id).payload['attachments_v1']['media'][0]
        if alias == 'hardlink':
            os.link(first_ref['path'], Path(first_ref['path']).with_name(name))
        other = await _submit(owner, 'other', [second])
        other_ref = db.admissions.get(admission_id=other.admission_id).payload['attachments_v1']['media'][0]
        same_file = os.path.samefile(first_ref['path'], other_ref['path'])
        if alias == 'missing-holder':
            Path(other_ref['path']).unlink()
        started = db.admissions.claim(epoch=owner.epoch, session_id='s')
        db.admissions.settle(epoch=owner.epoch, admission_id=receipt.admission_id,
            generation=started.generation, outcome='completed')
        removed = media.release_admission_media(owner.persistence, receipt.admission_id)
        assert removed == (0 if same_file or alias == 'missing-holder' else 1)
        if alias == 'missing-holder':
            assert Path(first_ref['path']).exists()
        else:
            assert Path(media.restore_native_media([other_ref])[0]).stat().st_size == 2048


class _StaleSize:
    """The attr a FUSE mount can serve right after a hardlink publish: real bytes, stale size."""

    def __init__(self, saved, reported):
        self._saved, self.st_size = saved, reported

    def __getattr__(self, name):
        return getattr(self._saved, name)


def _published(tmp_path, name='screenshot.png', size=4096):
    """A captured image after ``short_media_path(publish=True)`` hardlinked its short alias."""
    staged = Path(_staged(tmp_path, name, size)['path'])
    reference = media.capture_native_media([staged])[0]
    retained = Path(reference['path'])
    os.link(retained, retained.with_name('shared-link.png'))
    return retained, reference


def _counted_reads(monkeypatch, reads):
    """Record how many bytes each verification read pulls from a retained file."""
    opened = media._open_regular

    class _Counted:
        def __init__(self, source):
            self._source = source

        def read(self, size=-1):
            chunk = self._source.read(size)
            reads.append(len(chunk))
            return chunk

        def __getattr__(self, name):
            return getattr(self._source, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._source.__exit__(*exc)

    monkeypatch.setattr(media, '_open_regular', lambda path: _Counted(opened(path)))


def test_publish_with_a_stale_stat_size_still_restores_the_committed_bytes(tmp_path, monkeypatch):
    """gocryptfs reports the backing ciphertext file's size for ~1 s after ``os.link`` (#181482)."""
    retained, reference = _published(tmp_path)
    committed = retained.read_bytes()
    real_fstat = os.fstat

    def stale_size(fd):
        saved = real_fstat(fd)
        return _StaleSize(saved, saved.st_size + 378)  # 36267 plaintext -> 36645 ciphertext

    monkeypatch.setattr(os, 'fstat', stale_size)
    assert media.restore_native_media([reference]) == [str(retained)]
    assert retained.read_bytes() == committed


@pytest.mark.parametrize('tamper', ['truncated', 'appended', 'rewritten', 'reference-size-raised'])
def test_bytes_off_the_committed_digest_or_length_are_still_refused(tmp_path, monkeypatch, tamper):
    retained, reference = _published(tmp_path)
    committed = retained.read_bytes()
    if tamper == 'truncated':
        retained.write_bytes(committed[:-1])
    elif tamper == 'appended':
        retained.write_bytes(committed + bytes(8 * 1024 * 1024))
    elif tamper == 'rewritten':
        retained.write_bytes(bytes(len(committed)))
    else:
        reference = {**reference, 'size': reference['size'] + 1}
    reads = []
    _counted_reads(monkeypatch, reads)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        media.restore_native_media([reference])
    assert sum(reads) <= len(committed) + 1  # a file grown after commit is not hashed to EOF
