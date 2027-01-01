"""A settled API admission row keeps only what exact-retry projections read."""
import base64
import json
import os

import pytest

from gateway.session_api_media import compact_settled_api_payloads
from gateway.session_api_turn import admit_api_turn, recover_api_turns
from gateway.session_persistence import authority_persistence
from tests.fixtures.storage_holder import raw_holder

IMAGE = b'\x89PNG\r\n\x1a\n' + os.urandom(16 * 1024)
HISTORY = [{'role': 'user', 'content': 'earlier ' + 'x' * 4096}, {'role': 'assistant', 'content': 'reply'}]


def _image(header):
    return [{'type': 'text', 'text': 'what is this?'},
            {'type': 'image_url', 'image_url': {'url': header + base64.b64encode(IMAGE).decode()}}]


# An audio-only turn: no image media, so only the audio term can make the row a candidate.
AUDIO_B64 = base64.b64encode(b'RIFF' + os.urandom(8 * 1024)).decode()
AUDIO = [{'type': 'text', 'text': 'what is said?'}, {'type': 'input_audio', 'input_audio': {'data': AUDIO_B64, 'format': 'wav'}}]


def _no_audio(p):
    return AUDIO_B64 not in json.dumps(p) and 'input_audio' not in json.dumps(p)


def _stored(owner, admission_id):
    with raw_holder(owner.persistence)._read_ctx() as conn:
        return json.loads(conn.execute('SELECT payload_json FROM session_admissions WHERE admission_id=?',
                                       (admission_id,)).fetchone()[0])


# (case, request id, message, history, startup sweep instead of the per-row pass, check(stored payload))
CASES = [
    ('mixed-case-image', 'chat:k1', _image('DATA:IMAGE/PNG;BASE64,'), [], False,
     lambda p: 'BASE64,' not in json.dumps(p)),
    ('chat-history', 'chat:k2', 'next', HISTORY, False, lambda p: p['api_turn_v1']['history'] is None),
    ('runs-history-after-crash', 'run_k3', 'next', HISTORY, True, lambda p: p['api_turn_v1']['history'] is None),
    # Responses terminal replay rebuilds the chained snapshot from the row's history: it stays.
    ('responses-history-kept', 'responses:s:k4', 'next', HISTORY, False,
     lambda p: p['api_turn_v1']['history'] == HISTORY),
    ('responses-audio-only', 'responses:s:k5', AUDIO, [], False, _no_audio),
    ('responses-audio-only-after-crash', 'responses:s:k6', AUDIO, [], True, _no_audio),
]


@pytest.mark.parametrize('case,request_id,message,history,sweep,check', CASES, ids=[c[0] for c in CASES])
def test_settled_api_rows_drop_what_no_terminal_reader_needs(api, owner, case, request_id, message, history,
                                                             sweep, check):
    kwargs = dict(session_id='s-' + case, request_id=request_id, user_message=message, conversation_history=history)
    _, _, row = admit_api_turn(api, **kwargs)
    started = owner.persistence.admissions.claim(epoch=owner.epoch, session_id=row['target_session_id'])
    owner.persistence.admissions.settle(epoch=owner.epoch, admission_id=row['admission_id'],
                                        generation=started.generation, outcome='completed')
    if sweep:
        recover_api_turns(api)
    else:
        compact_settled_api_payloads(authority_persistence(owner), row['admission_id'])
    assert check(_stored(owner, row['admission_id'])), _stored(owner, row['admission_id'])
    # The digest is untouched: an exact retry still returns the settled admission.
    retry = admit_api_turn(api, **kwargs)[2]
    assert retry['admission_id'] == row['admission_id'] and retry['status'] == 'terminal'


def test_history_base64_image_compacts_to_digest_ref_not_omission():
    import hashlib
    from session_rules.api_payloads import RETAINED, compacted_api_payload

    png = b'\x89PNG\r\n\x1a\n' + b'retained-image-bytes'
    digest = hashlib.sha256(png).hexdigest()
    content = [{'type': 'text', 'text': 'what is this?'},
               {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}}]
    payload = {'text': [], 'api_turn_v1': {'media': [], 'history': [{'role': 'user', 'content': content}]}}
    out = compacted_api_payload(payload, 'responses:scope:key')
    history = out['api_turn_v1']['history']
    assert history[0]['content'] == [
        {'type': 'text', 'text': 'what is this?'},
        {'type': 'image_url', 'image_url': {'url': RETAINED + digest}}]
    assert base64.b64encode(png).decode() not in json.dumps(out)


def test_history_non_base64_and_string_image_url_compaction():
    import hashlib
    from session_rules.api_payloads import IMAGE_OMITTED, RETAINED, history_without_audio

    png = b'\x89PNG\r\n\x1a\n' + b'string-form-bytes'
    digest = hashlib.sha256(png).hexdigest()
    history = history_without_audio([
        {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png,hello'}}]},
        {'role': 'user', 'content': [{'type': 'image_url',
            'image_url': 'data:image/png;base64,' + base64.b64encode(png).decode()}]},
    ])
    assert history[0]['content'] == [IMAGE_OMITTED]
    assert history[1]['content'] == [{'type': 'image_url', 'image_url': {'url': RETAINED + digest}}]


def test_rehydrate_retained_images_restores_committed_bytes_and_degrades_on_miss(tmp_path, monkeypatch):
    import hashlib
    from gateway.session_api_media import rehydrate_retained_images
    from gateway.session_ingress_media import native_inputs_store
    from session_rules.api_payloads import RETAINED

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    png = b'\x89PNG\r\n\x1a\n' + b'rehydrate-me' * 4
    digest = hashlib.sha256(png).hexdigest()
    folder = native_inputs_store() / digest
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ('api_' + digest[:32] + '.png')).write_bytes(png)
    # Identical bytes under another name must not confuse the deterministic lookup.
    (folder / 'other-name.png').write_bytes(png)
    content = [{'type': 'image_url', 'image_url': {'url': RETAINED + digest}}]
    restored = rehydrate_retained_images(content)
    assert restored[0]['type'] == 'image_url'
    assert restored[0]['image_url']['url'] == 'data:image/png;base64,' + base64.b64encode(png).decode()

    missing = hashlib.sha256(b'never committed').hexdigest()
    assert rehydrate_retained_images(
        [{'type': 'image_url', 'image_url': {'url': RETAINED + missing}}]) == [
            {'type': 'text', 'text': '[Image no longer retained]'}]
    # A candidate whose bytes no longer match its digest is a miss, not a dangling restore.
    bad_digest = hashlib.sha256(b'original bytes').hexdigest()
    bad_folder = native_inputs_store() / bad_digest
    bad_folder.mkdir(parents=True, exist_ok=True)
    (bad_folder / ('api_' + bad_digest[:32] + '.png')).write_bytes(b'tampered bytes')
    assert rehydrate_retained_images(
        [{'type': 'image_url', 'image_url': {'url': RETAINED + bad_digest}}]) == [
            {'type': 'text', 'text': '[Image no longer retained]'}]
    # Plain (non-retained) parts, including string-valued image_url, pass through untouched.
    plain = [{'type': 'image_url', 'image_url': 'https://example.com/a.png'},
             {'type': 'image_url', 'image_url': {'url': 'https://example.com/b.png'}}]
    assert rehydrate_retained_images(plain) == plain


@pytest.mark.parametrize('error', [OSError, ValueError], ids=['oserror', 'valueerror'])
@pytest.mark.parametrize('root', ['native_inputs_root', '_media_root'], ids=['history', 'admitted'])
def test_rehydrate_retained_images_degrades_when_store_root_fails(monkeypatch, tmp_path, error, root):
    import hashlib
    from gateway import session_ingress_media
    from gateway.session_api_media import rehydrate_api_images, rehydrate_retained_images
    from session_rules.api_payloads import RETAINED

    def _unavailable():
        raise error('unusable root')

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    digest = hashlib.sha256(IMAGE).hexdigest()
    path = session_ingress_media.native_inputs_store() / digest / ('api_' + digest[:32] + '.png')
    path.parent.mkdir(parents=True)
    path.write_bytes(IMAGE)
    media = [{'sha256': digest, 'path': str(path), 'size': len(IMAGE)}]
    monkeypatch.setattr(session_ingress_media, root, _unavailable)
    content = [{'type': 'image_url', 'image_url': {'url': RETAINED + digest}},
               {'type': 'text', 'text': 'kept'}]
    restored = (rehydrate_api_images(content, media) if root == '_media_root'
                else rehydrate_retained_images(content))
    assert restored == [
        {'type': 'text', 'text': '[Image no longer retained]'},
        {'type': 'text', 'text': 'kept'}]


@pytest.mark.asyncio
async def test_responses_history_rehydration_runs_off_the_event_loop(api, owner, monkeypatch):
    import threading

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway import session_api_media
    from gateway.session_results import execution_result

    async def handle(event):
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    owner.runner._handle_message = handle
    store = api._current_response_store()
    store.put('resp_prev', {'conversation_history': [{'role': 'user', 'content': 'earlier'}],
                            'instructions': None, 'session_id': None})
    loop_thread = threading.get_ident()
    threads = []
    restore = session_api_media.rehydrate_retained_images

    def _spy(content):
        threads.append(threading.get_ident())
        return restore(content)

    monkeypatch.setattr(session_api_media, 'rehydrate_retained_images', _spy)
    app = web.Application()
    app.router.add_post('/v1/responses', api._handle_responses)
    body = {'input': 'next', 'previous_response_id': 'resp_prev'}
    headers = {'Idempotency-Key': 'rehydrate-off-loop'}
    async with TestClient(TestServer(app)) as client:
        first = await client.post('/v1/responses', json=body, headers=headers)
        assert first.status == 200, await first.text()
        # previous_response_id snapshot load and the new admission both rehydrated history.
        assert threads, 'history rehydration did not run'
        assert loop_thread not in threads, 'history rehydration ran on the event loop'
        threads.clear()
        # Drop only the replay record so the retry reaches admitted-row rehydration.
        store._conn.execute("DELETE FROM responses WHERE response_id LIKE 'idem:%'")
        store._conn.commit()
        second = await client.post('/v1/responses', json=body, headers=headers)
        assert second.status == 200, await second.text()
        assert threads, 'admitted-row rehydration did not run'
        assert loop_thread not in threads, 'history rehydration ran on the event loop'
