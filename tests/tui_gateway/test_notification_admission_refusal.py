"""A refused legacy turn is not a completion delivery receipt."""
import logging
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from tui_gateway import prompt_turn, server, session_notifications
from tui_gateway.method_ctx import rebind
from tui_gateway.session_lifecycle import _session_turn_admission


@pytest.mark.parametrize('kind', ['async_delegation', 'completion'])
def test_refused_notification_retains_result_without_spending_attempts(tmp_path, kind):
    from tests.gateway.test_completion_admission import pending
    from agent.subagents import background as delegation
    from terminal_backends.process_registry import process_registry

    event = pending('owned', 'refused-notification') if kind == 'async_delegation' else {
        'type': 'completion', 'session_id': 'owned-process', 'session_key': 'owned'}
    session = {'history_lock': threading.RLock(), '_closing': True, 'running': True}
    emitted, failures, backoffs = [], [], []
    # Keep release/admission and retry bookkeeping real; only remove wall-clock waiting.
    namespace = dict(time=SimpleNamespace(time=time.time, sleep=backoffs.append),
        logger=logging.getLogger(__name__),
        _emit=lambda *args: emitted.append(args),
        _session_turn_admission=_session_turn_admission,
        _release_hosted_room_turn_slot=server._release_hosted_room_turn_slot,
        _NOTIF_REFUSAL_BACKOFF_S=session_notifications._NOTIF_REFUSAL_BACKOFF_S,
        _NOTIF_REFUSAL_BACKOFF_MAX_S=session_notifications._NOTIF_REFUSAL_BACKOFF_MAX_S,
        _ensure_active_session_slot=lambda *args: None,
        _notif_log_failure=lambda *args: failures.append(args))
    for module, names in [(prompt_turn, ('_admit_prompt_turn', '_run_prompt_submit')),
                          (session_notifications, ('_notif_submit', '_notif_claim_turn', '_notif_release_turn',
                           '_notif_release_claim', '_notif_refusal_backoff', '_notif_dispatch_event',
                           '_notif_dispatch_completions', '_async_delegation_display_metadata'))]:
        for name in names:
            namespace[name] = rebind(getattr(module, name), namespace)
    # Also bind the retry helper when present; old code must fail on the receipt, not an absent test import.
    if hasattr(session_notifications, '_notif_defer_event'):
        namespace['_notif_defer_event'] = rebind(session_notifications._notif_defer_event, namespace)
    # The dispatcher binds the session's DB row before admission; this session has no store.
    namespace['_ensure_session_db_row'] = lambda _session: True
    original_queue = process_registry.completion_queue
    process_registry.completion_queue = queue.Queue()
    try:
        for _ in range(10):
            session['running'] = kind == 'async_delegation'
            if kind == 'async_delegation':
                namespace['_notif_dispatch_event']('live', session, event, 'nonhuman summary')
                record = delegation.get_durable_delegation(event['delegation_id'])
                assert (record['delivery_state'], record['delivery_attempts']) == ('pending', 0), record
            else:
                namespace['_notif_dispatch_completions']('live', session, [(event, 'result')],
                    SimpleNamespace(completion_queue=process_registry.completion_queue,
                                    is_completion_consumed=lambda _: False), None)
            assert process_registry.completion_queue.get_nowait() == event
            assert session['running'] is False
        assert not any(e[0] == 'message.start' for e in emitted), emitted
        assert failures == [], failures
        assert len(backoffs) == 10
        accepted = []
        def accept(*args, **kwargs):
            accepted.append((args, kwargs))
            return True
        namespace['_run_prompt_submit'] = accept
        session['running'] = kind == 'async_delegation'
        if kind == 'async_delegation':
            namespace['_notif_dispatch_event']('live', session, event, 'nonhuman summary')
            assert delegation.get_durable_delegation(event['delegation_id'])['delivery_state'] == 'delivered'
            assert accepted[0][1]['display_kind'] == 'async_delegation_complete'
        else:
            namespace['_notif_dispatch_completions']('live', session, [(event, 'result')],
                SimpleNamespace(completion_queue=process_registry.completion_queue,
                                is_completion_consumed=lambda _: False), None)
        assert len(accepted) == 1 and process_registry.completion_queue.empty()
    finally:
        process_registry.completion_queue = original_queue
