"""A refused legacy turn is not a completion delivery receipt."""
import logging
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from tui_gateway import prompt_turn, session_notifications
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
    emitted = []
    namespace = dict(time=time, threading=threading, logger=logging.getLogger(__name__),
        _emit=lambda *args: emitted.append(args),
        _session_turn_admission=_session_turn_admission,
        _ensure_active_session_slot=lambda *args: None,
        _notif_log_failure=lambda *args: None,
        _notif_refusal_backoff=lambda session: None)
    for module, names in [(prompt_turn, ('_admit_prompt_turn', '_run_prompt_submit')),
                          (session_notifications, ('_notif_submit', '_notif_claim_turn', '_notif_release_turn',
                           '_notif_release_claim',
                           '_notif_dispatch_event', '_notif_dispatch_completions', '_notif_restore_completions',
                           '_notif_process_completion_receipt', '_async_delegation_display_metadata'))]:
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
                claim = delegation.claim_event_delivery(event, "test-tui")
                namespace['_notif_dispatch_event']('live', session, event, 'nonhuman summary', claim)
                record = delegation.get_durable_delegation(event['delegation_id'])
                assert (record['delivery_state'], record['delivery_attempts']) == ('pending', 0), record
            else:
                namespace['_notif_dispatch_completions']('live', session, [(event, 'result')],
                    SimpleNamespace(completion_queue=process_registry.completion_queue,
                                    is_completion_consumed=lambda _: False), None)
            assert process_registry.completion_queue.get_nowait() == event
            assert session['running'] is False
        assert not any(e[0] == 'message.start' for e in emitted), emitted
        accepted = []
        def accept(*args, **kwargs):
            accepted.append((args, kwargs))
            return True
        namespace['_run_prompt_submit'] = accept
        session['running'] = kind == 'async_delegation'
        if kind == 'async_delegation':
            claim = delegation.claim_event_delivery(event, "test-tui")
            namespace['_notif_dispatch_event']('live', session, event, 'nonhuman summary', claim)
            assert delegation.get_durable_delegation(event['delegation_id'])['delivery_state'] == 'delivered'
            assert accepted[0][1]['display_kind'] == 'async_delegation_complete'
        else:
            namespace['_notif_dispatch_completions']('live', session, [(event, 'result')],
                SimpleNamespace(completion_queue=process_registry.completion_queue,
                                is_completion_consumed=lambda _: False), None)
        assert len(accepted) == 1 and process_registry.completion_queue.empty()
    finally:
        process_registry.completion_queue = original_queue


@pytest.mark.parametrize("blocked", ["_turn_cancel_requested", "_finalized"])
def test_notification_cannot_bypass_stop_or_session_teardown(monkeypatch, blocked):
    from tui_gateway import server
    from agent.subagents import background as delegation

    session = {"history_lock": threading.RLock(), "running": False, "history": [], blocked: True}
    registry = SimpleNamespace(completion_queue=queue.Queue(), completion_routing_lock=threading.RLock())
    event = {"type": "async_delegation", "delegation_id": "stop-fenced", "session_key": "stored"}
    claims = []
    monkeypatch.setattr(delegation, "claim_event_delivery", lambda *a: claims.append(a) or "token")
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    server._notif_handle_ready("sid", session, [event], set(), registry, lambda e: "new result", None, owned=True)
    assert claims == []
    assert session["running"] is False
    assert registry.completion_queue.get_nowait() == event


def test_failed_notification_dispatch_does_not_release_racing_human_claim(monkeypatch):
    from tui_gateway import server
    from agent.subagents import background as delegation

    notification, human = object(), object()
    session = {"history_lock": threading.RLock(), "running": True, "_notif_turn_claim": notification}
    event = {"type": "async_delegation", "delegation_id": "dispatch-race"}
    released = []
    def replaced_then_failed(*args, **kwargs):
        session["_notif_turn_claim"] = human
        raise RuntimeError("new human already owns the turn")
    monkeypatch.setattr(server, "_run_prompt_submit", replaced_then_failed)
    monkeypatch.setattr(delegation, "release_event_delivery", lambda event, claim: released.append(claim))
    monkeypatch.setattr(delegation, "get_event_delivery_state", lambda event: "delivered")
    server._notif_dispatch_event("sid", session, event, "new result", "delivery-token")
    assert released == ["delivery-token"]
    assert session["running"] is True
    assert session["_notif_turn_claim"] is human
