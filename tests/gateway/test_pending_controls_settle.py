"""An approval answered on another surface withdraws the pending-controls card.

The Discord/Slack button and typed /approve paths resolve the gate entry
directly; only approval.respond and session commands called snapshot, so a
Desktop card for the same session stayed open after the command had run.
"""
import threading
from types import SimpleNamespace

import gateway.session_pending_controls as spc


def _controls(monkeypatch):
    published = []
    observers = {}
    active = [{'request_id': 'a1'}]
    monkeypatch.setattr(spc, 'observe_gateway_settle',
                        lambda route, prompt_id, callback: observers.update({prompt_id: callback}) or True)
    monkeypatch.setattr(spc, 'list_gateway_approvals', lambda route: list(active))
    events = SimpleNamespace(
        lock=threading.RLock(),
        publish=lambda session_id, payload, event_type=None: published.append(event_type))
    controls = spc.PendingControls(events)
    controls.register('s', 'route', 1, {'request_id': 'a1', 'command': 'ls', 'description': 'list'})
    return controls, published, observers, active


def test_external_answer_publishes_approval_settled(monkeypatch):
    controls, published, observers, active = _controls(monkeypatch)
    active.clear()  # the Discord button resolved the gate entry
    observers['a1']('resolved')
    assert published == ['approval.request', 'approval.settled']
    assert controls.snapshot('s', 1) == ()
    assert published.count('approval.settled') == 1


def test_respond_then_settle_publishes_settled_once(monkeypatch):
    controls, published, observers, active = _controls(monkeypatch)

    def resolve(route, choice, request_id=None):
        active.clear()
        return 1

    monkeypatch.setattr(spc, 'resolve_gateway_approval', resolve)
    assert controls.respond('s', 1, 'a1', {'choice': 'once'})['status'] == 'resolved'
    observers['a1']('resolved')  # the wait thread settles after respond's snapshot
    assert published == ['approval.request', 'approval.settled']


def test_answer_during_card_delivery_withdraws_desktop_card(monkeypatch):
    """A button tap or /approve that lands while the chat card is still being
    delivered settles the gate entry before register can observe it; the
    Desktop card must still be withdrawn."""
    from approval import gate
    from gateway import local_viewer_events
    from gateway.run_turn_runner import TurnRunner

    active = [{'request_id': 'a1'}]
    monkeypatch.setattr(gate, 'list_gateway_approvals', lambda route: list(active))
    monkeypatch.setattr(local_viewer_events, 'prompt_timeout_s', lambda runner, kind: None)
    # At register time the entry is already gone, so observing the settle fails.
    monkeypatch.setattr(spc, 'observe_gateway_settle', lambda route, prompt_id, callback: False)
    monkeypatch.setattr(spc, 'list_gateway_approvals', lambda route: list(active))
    published = []
    events = SimpleNamespace(
        lock=threading.RLock(),
        publish=lambda session_id, payload, event_type=None: published.append(event_type))
    controls = spc.PendingControls(events)
    authority = SimpleNamespace(
        check_approval_generation=lambda session_id, generation: None,
        register_approval=lambda session_id, generation, route, data, timeout_s=None:
            controls.register(session_id, route, generation, data, timeout_s=timeout_s),
        sessions={'s': SimpleNamespace(controls=controls)})
    runner = TurnRunner.__new__(TurnRunner)
    runner._approval_owner = (authority, 's', 1)
    runner._ctx = SimpleNamespace(session_key='route')
    runner._render_approval_sync = lambda data: active.clear()  # answered during delivery
    runner._approval_notify_sync({'request_id': 'a1', 'command': 'ls', 'description': 'list'})
    assert published == ['approval.request', 'approval.settled']
    assert controls.snapshot('s', 1) == ()
