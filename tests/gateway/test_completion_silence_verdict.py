"""A durable silence verdict wins over the local viewer's streamed-final fallback."""
import pytest

from gateway.session_settlement_recovery import completion_payload


@pytest.mark.parametrize('transformed', [False, True])
def test_silenced_receipt_never_refills_from_raw_stored_prose(transformed):
    captured = {'result': {
        'local_viewer': True, 'silenced': True, 'completed': True,
        'final_response': 'Held prose from before the verdict.',
        'response_transformed': transformed,
    }}
    for response in (None, ''):
        complete = completion_payload(
            {'admission_id': 'wake', 'request_id': 'wake-input'},
            {'outcome': 'completed'}, response, captured)
        assert complete['text'] == complete['content'] == ''
        assert complete['status'] == 'complete' and complete['silent'] is True


def test_non_silent_local_stream_still_carries_its_final():
    captured = {'result': {
        'local_viewer': True, 'silenced': False, 'completed': True,
        'final_response': 'A useful normal reply.',
    }}
    complete = completion_payload(
        {'admission_id': 'human', 'request_id': 'human-input'},
        {'outcome': 'completed'}, None, captured)
    assert complete['text'] == complete['content'] == 'A useful normal reply.'
    assert 'silent' not in complete
