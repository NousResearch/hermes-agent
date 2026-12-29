"""Media a ``/steer``, side agent or ``/review``/``/refine`` captures has no admission row: it is held
against every release while its agent may still read it (a shared content-addressed path settling
under another admission must not unlink it), and the hourly sweep's orphan pass collects it once
main's media age passes, so it never leaks."""
import asyncio
import os
import threading
import time
from pathlib import Path

import pytest

import gateway.session_ingress_media as media_module
from gateway.session_ingress_media import (_media_root, capture_lease, capture_native_media, hold_unadmitted_media,
                                           release_admission_media)
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(media_module, '_last_sweep', {})
    monkeypatch.setattr(media_module, '_holds', {})
    return tmp_path


def _staged(name=b'%PDF-1.4 shared'):
    from gateway.platforms.base import get_document_cache_dir
    staged = get_document_cache_dir() / 'doc_1_report.pdf'
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(name)
    return staged


def _settle(db, media, request_id='m1'):
    epoch = db.runtime.begin_epoch(instance_id='owner')
    row, _ = db.admissions.admit(epoch=epoch, principal_id='p', session_id='s', request_id=request_id,
                                 payload={'text': 'x', 'native_text_v1': {'media': media}})
    claim = db.admissions.claim(epoch=epoch, session_id='s')
    db.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=claim.generation, outcome='completed')
    return row


def test_shared_path_survives_another_admissions_release_while_held(home):
    db = storage_handle(home)
    try:
        seed_session(db, 's', 'telegram')
        media = capture_native_media([_staged()])
        alias = media_module.short_media_path(Path(media[0]['path']))
        assert alias is not None and alias.samefile(media[0]['path'])
        row = _settle(db, media)
        # The same bytes under the same name, captured by a side verb: one retained path, no admission.
        with capture_lease():
            side = capture_native_media([_staged()])
            hold_unadmitted_media(reference['path'] for reference in side)
        assert side[0]['path'] == media[0]['path']
        release_admission_media(storage_handle(home), row.admission_id)
        assert os.path.exists(side[0]['path']), 'a side agent still reading it lost its file'
        # Without the hold the same release collects it (the transcript names nothing).
        media_module._holds.clear()
        media_module._last_sweep.clear()
        release_admission_media(storage_handle(home), row.admission_id)
        assert not os.path.exists(side[0]['path'])
        assert not alias.exists()
    finally:
        db.close()


def test_aged_unadmitted_capture_is_swept_even_when_a_transcript_names_it(home):
    db = storage_handle(home)
    try:
        seed_session(db, 's', 'telegram')
        with capture_lease():
            named = capture_native_media([_staged(b'%PDF-1.4 named')])
            hold_unadmitted_media(reference['path'] for reference in named)
        from gateway.platforms.base import get_document_cache_dir
        other = get_document_cache_dir() / 'doc_2_other.pdf'
        other.write_bytes(b'%PDF-1.4 orphan')
        with capture_lease():
            orphan = capture_native_media([other])
            hold_unadmitted_media(reference['path'] for reference in orphan)
        seed_messages(db, 's', {'role': 'user', 'content': f"It is saved at: {named[0]['path']}."})
        # An unrelated settlement triggers the hourly sweep: both still within their age and hold.
        _staged(b'%PDF-1.4 trigger')
        row = _settle(db, capture_native_media([_staged(b'%PDF-1.4 trigger')]))
        release_admission_media(storage_handle(home), row.admission_id)
        assert os.path.exists(named[0]['path']) and os.path.exists(orphan[0]['path'])
        old = time.time() - 25 * 3600
        for path in (named[0]['path'], orphan[0]['path']):
            os.utime(path, (old, old))
        media_module._holds.clear()  # the hold expires with the same age
        media_module._last_sweep.clear()
        release_admission_media(storage_handle(home), row.admission_id)
        assert not os.path.exists(orphan[0]['path']), 'an unadmitted capture leaked past the media age'
        assert not os.path.exists(named[0]['path']), 'the note that names it kept it for ever'
    finally:
        db.close()


def test_a_steered_photo_ages_out_but_a_hosted_document_stays(home):
    """Its own note names a steered photo for as long as the chat lives, so that cannot hold it; a restart
    before the media age (the in-memory hold is gone) still keeps it for a side agent or reviewer."""
    from gateway.platforms.base import get_image_cache_dir
    from gateway.session_busy_controls import steer_attachments, steer_media_text
    from gateway.session_hosted_attachments import HOSTED_DOCUMENT_LINE
    db = storage_handle(home)
    try:
        seed_session(db, 's', 'telegram')
        staged = get_image_cache_dir() / 'img_1.png'
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(b'\x89PNG\r\n\x1a\n' + b'0' * 16)
        paths, mimes = asyncio.run(steer_attachments(None, [{'path': str(staged), 'mime': 'image/png'}]))
        hosted = capture_native_media([_staged(b'%PDF-1.4 room')])[0]['path']
        seed_messages(db, 's', {'role': 'user', 'content': steer_media_text('look', paths, mimes)},
                      {'role': 'user', 'content': f'read it{HOSTED_DOCUMENT_LINE}{hosted}\n'})
        media_module._holds.clear()
        for age_hours, photo_kept in ((23, True), (25, False)):
            media_module._last_sweep.clear()
            media_module.sweep_settled_media(db, now=time.time() + age_hours * 3600)
            assert (os.path.exists(paths[0]), os.path.exists(hosted)) == (photo_kept, True), age_hours
    finally:
        db.close()


def test_the_sweep_collects_an_encode_whose_clip_is_gone(home):
    """One finished after its clip was released, and one an earlier version left inside the clip's folder."""
    db = storage_handle(home)
    try:
        seed_session(db, 's', 'telegram')
        clip, gone = (Path(capture_native_media([_staged(data)])[0]['path']) for data in (b'clip', b'gone'))
        hold_unadmitted_media([clip])
        kept, late = media_module.kept_encode_path(clip), media_module.kept_encode_path(gone)
        media_module.release_unheld_media(db, [{'path': str(gone), 'sha256': gone.parent.name}])
        earlier = clip.with_name('.sent.mp4')
        for encode in (kept, late, earlier):
            encode.parent.mkdir(exist_ok=True)
            encode.write_bytes(b'encode')
        media_module._sweep_unadmitted_media(db, time.time() + 60, settled=set())
        assert (clip.exists(), kept.exists(), late.exists(), earlier.exists()) == (True, True, False, False)
    finally:
        db.close()


@pytest.mark.parametrize('collector', ['release', 'sweep'])
def test_collecting_an_encode_never_takes_the_one_a_new_capture_uses(home, monkeypatch, collector):
    """The same clip arrives again just as the folder is found gone, and its agent keeps an encode."""
    db = storage_handle(home)
    try:
        clip = Path(capture_native_media([_staged(b'clip')])[0]['path'])
        encode, folder = media_module.kept_encode_path(clip), clip.parent
        reference = {'path': str(clip), 'sha256': folder.name}
        encode.write_bytes(b'old')

        def attach_again():
            capture_native_media([_staged(b'clip')])
            encode.write_bytes(b'new')

        arrival = threading.Thread(target=attach_again)

        def arrive_after(real):
            def call(path, *args, **kwargs):
                result = real(path, *args, **kwargs)
                if path == folder and arrival.ident is None:
                    arrival.start()
                    arrival.join(1)  # runs to the end unless the collector holds it off
                return result
            return call

        if collector == 'release':
            monkeypatch.setattr(Path, 'rmdir', arrive_after(Path.rmdir))
            media_module.release_unheld_media(db, [reference])
        else:
            clip.unlink()
            folder.rmdir()
            monkeypatch.setattr(Path, 'exists', arrive_after(Path.exists))
            media_module._sweep_unadmitted_media(db, time.time() - 60, settled=set())
        arrival.join()
        assert clip.read_bytes() == b'clip' and encode.read_bytes() == b'new'
    finally:
        db.close()


@pytest.mark.platforms('linux')
def test_orphan_sweep_never_follows_a_redirected_media_root(home):
    db = storage_handle(home)
    try:
        root = media_module.native_inputs_store()
        root.parent.mkdir(parents=True, exist_ok=True)
        foreign = home / 'other-profile' / 'native-inputs'
        file = foreign / ('a' * 64) / 'report.pdf'
        file.parent.mkdir(parents=True)
        file.write_bytes(b'other profile')
        root.symlink_to(foreign, target_is_directory=True)
        media_module._sweep_unadmitted_media(db, time.time() + 60, settled=set())
        assert file.read_bytes() == b'other profile'
    finally:
        db.close()


def test_hold_expires_with_the_media_age(home):
    hold_unadmitted_media(['/x'], now=time.time() - 25 * 3600)
    assert not media_module._held_unadmitted('/x')
    hold_unadmitted_media(['/y'])
    assert media_module._held_unadmitted('/y') and '/x' not in media_module._holds


def test_steer_attachments_holds_its_capture_after_the_lease(home, monkeypatch):
    from gateway.session_busy_controls import steer_attachments
    from gateway.platforms.base import get_image_cache_dir
    staged = get_image_cache_dir() / 'img_1.png'
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(b'\x89PNG\r\n\x1a\n' + b'0' * 16)
    paths, mimes = asyncio.run(steer_attachments(None, [{'path': str(staged), 'mime': 'image/png'}]))
    assert mimes == ['image/png'] and not media_module._leases
    assert media_module._held_unadmitted(paths[0])
    assert os.path.dirname(os.path.dirname(paths[0])) == str(_media_root())


def test_a_hosted_document_survives_a_sweep_its_turn_ends_during(home, monkeypatch):
    """The turn writes its document line and settles right after the sweep read the transcript."""
    from gateway.session_hosted_attachments import HOSTED_DOCUMENT_LINE
    db = storage_handle(home)
    try:
        seed_session(db, 's', 'telegram')
        hosted = capture_native_media([_staged(b'%PDF-1.4 room')])[0]['path']
        text = f'read it{HOSTED_DOCUMENT_LINE}{hosted}\n'
        epoch = db.runtime.begin_epoch(instance_id='owner')
        row, _ = db.admissions.admit(epoch=epoch, principal_id='p', session_id='s', request_id='hosted:r:1',
                                     payload={'text': text})
        admissions, ended = type(db.admissions), []
        read = admissions.history_mentions

        def read_then_end(self, references, **kwargs):
            found = read(self, references, **kwargs)
            if not ended:
                ended.append(True)
                claim = db.admissions.claim(epoch=epoch, session_id='s')
                seed_messages(db, 's', {'role': 'user', 'content': text})
                db.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=claim.generation,
                                     outcome='completed')
            return found

        monkeypatch.setattr(admissions, 'history_mentions', read_then_end)
        media_module._sweep_unadmitted_media(db, time.time() + 60, settled=set())
        assert ended and os.path.exists(hosted)
    finally:
        db.close()
