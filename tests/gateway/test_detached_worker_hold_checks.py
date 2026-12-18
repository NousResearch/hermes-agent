"""The owner's re-checks of a detached worker it could not verify at boot (``gateway.detached_workers``)."""

import asyncio
import logging
import time
from types import SimpleNamespace

import pytest

from gateway import session_detached_workers as detached


def _authority(persistence, holds):
    return SimpleNamespace(retiring=False, runner=SimpleNamespace(_draining=False), epoch=2, persistence=persistence,
                           detached_hold_slots=holds, _detached_hold_checks={}, detached_resume_slots={})


def _hold(*, deadline_in):
    now = time.time()
    return {'execution_id': 'admission-worker:a', 'admission_id': 'a', 'target_session_id': 'held-session',
            'pid': 4242, 'first_detected_at': now, 'check_deadline_at': now + deadline_in}


@pytest.mark.asyncio
async def test_a_hold_check_that_crashes_is_logged(caplog):
    def recheck(**_):
        raise RuntimeError('store went away')

    hold = _hold(deadline_in=30)
    authority = _authority(SimpleNamespace(worker_executions=SimpleNamespace(recheck_detached_hold=recheck)),
                           {hold['execution_id']: hold})
    with caplog.at_level(logging.ERROR, logger=detached.__name__):
        detached.schedule_unverified_checks(authority)
        task = authority._detached_hold_checks[hold['execution_id']]
        with pytest.raises(RuntimeError, match='store went away'):
            await task
        await asyncio.sleep(0)
    assert 'hold check died' in caplog.text and 'store went away' in caplog.text
