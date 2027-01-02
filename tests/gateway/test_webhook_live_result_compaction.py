"""Live-result compaction preserves the webhook final and its frozen delivery policy."""
import time
from types import SimpleNamespace

import pytest

from gateway.platforms.webhook_ingress import recover_bot_chat_finals
from gateway.session_results import admission_result
from persistence.authority.vocabulary import RETRY_HORIZON_S
from persistence.sqlite.housekeeping import _settled_results
from tests.gateway.test_webhook_final_intent import intent, transport
from tests.gateway.test_webhook_finalization_recovery import settled_before_finalizer


@pytest.mark.asyncio
@pytest.mark.parametrize('suppressed', [False, True])
async def test_live_result_compaction_keeps_committed_final_and_source_policy(monkeypatch, suppressed):
    policy = dict(disposition='suppressed' if suppressed else 'pending', category='diagnostic',
                  text='' if suppressed else 'original diagnostic', reason='source_policy' if suppressed else None)
    async with settled_before_finalizer(deliver='bot-chat', final_response='original diagnostic',
                                       outcome='failed', presentation=policy) as (_, _, _, _, authority, row):
        clock = SimpleNamespace(now=time.time())
        monkeypatch.setattr(_settled_results, 'time', SimpleNamespace(time=lambda: clock.now))
        assert authority.persistence.maintenance.compact_settled_results() == 0
        clock.now += RETRY_HORIZON_S + 1
        assert authority.persistence.maintenance.compact_settled_results() == 1
        saved = admission_result(authority.persistence, row['admission_id'])
        assert saved is not None
        assert saved['result']['final_response'] == 'original diagnostic'
        assert saved['webhook_presentation'] == policy
        _, calls = transport(monkeypatch, status='settled')
        scheduled = []
        authority._schedule = scheduled.append
        await recover_bot_chat_finals(authority)
        before = intent(authority, row['admission_id'])
        assert before is not None
        assert before['source_outcome'] == 'failed'
        assert before['category'] == 'diagnostic'
        assert before['state'] == ('suppressed' if suppressed else 'settled')
        assert len(calls) == (0 if suppressed else 1)
        await recover_bot_chat_finals(authority)
        after = intent(authority, row['admission_id'])
        assert after is not None and after['delivery_id'] == before['delivery_id']
        assert len(calls) == (0 if suppressed else 1)
        assert not scheduled
