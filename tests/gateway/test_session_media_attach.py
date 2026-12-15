"""Authority ``media.attach_bytes``: an audio file or video staged for the next plain prompt.submit.

The classic CLI and the canonical TUI run on the session authority, so a clip must reach admission
as the original FILE (``{path, mime}``), never as pre-built frames: native routing builds its own parts.
"""
import base64
import io
import wave
from pathlib import Path

import pytest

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


async def _attach(conn, data, filename):
    params = {'session_id': 's', 'content_base64': base64.b64encode(data).decode(), 'filename': filename}
    return await conn.dispatch({'id': 1, 'method': 'media.attach_bytes', 'params': params})


@pytest.mark.asyncio
async def test_staged_clip_rides_the_next_plain_submit_as_an_audio_attachment(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        owner = _attach_connection(_make_authority(home, db, monkeypatch))

        reply = await _attach(owner, _wav(), 'beeps.wav')
        assert reply['result']['kind'] == 'audio' and reply['result']['mime'] == 'audio/wav', reply
        assert Path(reply['result']['path']).suffix == '.wav'

        assert 'result' in await _submit(owner, 'clip-1', 'How many beeps?')
        assert _admission_payload(db, 'clip-1')['attachments_v1']['media_types'] == ['audio/wav']
        await owner.close()


@pytest.mark.asyncio
async def test_a_non_media_upload_is_refused(tmp_path, monkeypatch):
    home = tmp_path / 'owner'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        owner = _attach_connection(_make_authority(home, db, monkeypatch))

        reply = await _attach(owner, b'hello', 'notes.txt')

        assert reply['error']['message'].startswith('invalid_params') or 'invalid' in str(reply['error']), reply
        assert not owner.staged_images.get('s')
        await owner.close()
