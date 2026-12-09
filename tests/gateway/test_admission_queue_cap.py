"""A session's durable FIFO holds at most main's busy-queue cap of queued inputs (N62), paused or not (B2-07)."""
import logging

import pytest

from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit


@pytest.mark.asyncio
async def test_queued_inputs_past_the_cap_are_refused_queue_full_and_retries_replay(tmp_path, monkeypatch, caplog):
    db, authority = _authority(tmp_path, monkeypatch)
    store = authority.persistence
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # one turn runs forever: nothing drains
    with db:
        for n in range(ADMISSION_QUEUE_MAX):
            await _submit(authority, f'r{n}')
        with caplog.at_level(logging.WARNING, logger='persistence.sqlite.authority._admission_store'):
            with pytest.raises(AuthorityRefusal) as refused:
                await _submit(authority, 'overflow')
        assert refused.value.reason == 'queue_full'
        assert any('queue_full' in rec.message and f'{ADMISSION_QUEUE_MAX}/{ADMISSION_QUEUE_MAX}' in rec.message
                   for rec in caplog.records)
        assert len(store.admissions.list(session_id='s')) == ADMISSION_QUEUE_MAX
        # An exact retry of accepted input is a replay, never a refusal.
        assert (await _submit(authority, 'r0')).status == 'queued'

        # Paused behind an unknown turn (B2-07): main's cap still holds, so the backlog that runs after
        # Discard stays bounded. The paused head is the in-flight turn (main never counted it either).
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET status='unknown' WHERE request_id='r0'"))
        assert (await _submit(authority, 'refill')).status == 'queued'
        for request_id in ('paused-overflow', 'paused-overflow-2'):
            with pytest.raises(AuthorityRefusal) as paused:
                await _submit(authority, request_id)
            assert paused.value.reason == 'queue_full'
        assert len(store.admissions.list(session_id='s')) == ADMISSION_QUEUE_MAX + 1
