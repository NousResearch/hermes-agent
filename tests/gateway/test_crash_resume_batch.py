"""A boot resume batches only with the members of the execution that was lost: the recovery note replaces
its input, so a fresh follower claimed with it would never reach the model."""
from types import SimpleNamespace

import pytest

from gateway import session_queue_batch
from gateway.config import Platform


def _row(name, marker=None):
    return {'admission_id': name, 'request_id': name, 'principal_id': 'uid:1', 'status': 'queued', 'intent': None,
            'payload': {'text': name, 'local_operator_v1': True, **({'crash_resume_v1': marker} if marker else {})}}


_BATCH = {'attempt': 1, 'stored': True, 'batch': 'a'}


@pytest.mark.asyncio
@pytest.mark.parametrize('rows, expected', [
    ([_row('a', {'attempt': 1, 'stored': True}), _row('b'), _row('c')], []),
    ([_row('a', {'attempt': 1, 'stored': True}), _row('b', {'attempt': 1, 'stored': True})], []),
    ([_row('a', _BATCH), _row('b', _BATCH), _row('c')], ['a', 'b']),
    ([_row('a'), _row('b'), _row('c')], ['a', 'b', 'c']),
])
async def test_a_resumed_execution_never_absorbs_fresh_input(monkeypatch, rows, expected):
    async def valid(*_args):
        return None
    monkeypatch.setattr(session_queue_batch, '_validate', valid)
    monkeypatch.setattr(session_queue_batch, 'is_viewer_input', lambda _row: True)
    live = SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), subscribers={'v': 1}, held_requests=set())
    batch = await session_queue_batch.ready_batch(None, SimpleNamespace(session_id='s'), live, rows)
    assert [row['admission_id'] for row in batch] == expected
