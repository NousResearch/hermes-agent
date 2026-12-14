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
