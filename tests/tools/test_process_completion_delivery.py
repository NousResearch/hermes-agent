"""Process event snapshots share claims without confusing retries or profile generations."""
from tools import process_completion_delivery as delivery
from terminal_backends.process_registry import ProcessRegistry


def test_routing_lock_is_shared_when_registry_has_no_native_lock():
    registry = ProcessRegistry()
    native_lock = getattr(registry, "completion_routing_lock", None)
    lock = delivery.routing_lock(registry)
    if native_lock is None:
        assert registry.completion_routing_lock is lock
    else:
        assert native_lock is lock
    assert delivery.routing_lock(registry) is lock


def test_snapshot_identity_and_stale_tokens_cannot_settle_a_retry():
    registry = ProcessRegistry()
    event = {"type": "completion", "profile_home": "profile-a", "session_id": "proc_one", "started_at": 123}
    snapshot = dict(event)
    first = delivery.claim(registry, event, "tool-boundary")
    assert first is not None
    assert delivery.claim(registry, snapshot, "fallback") is None
    assert not delivery.release(registry, event, "wrong-token")
    assert delivery.release(registry, event, first)
    second = delivery.claim(registry, snapshot, "fallback")
    assert second is not None and second != first
    assert not delivery.acknowledge(registry, event, first)
    assert not delivery.release(registry, event, first)
    assert delivery.acknowledge(registry, snapshot, second)
    assert delivery.delivered(registry, event)
    assert delivery.claim(registry, event, "stale-poller-snapshot") is None


def test_profile_and_process_generation_are_part_of_delivery_identity():
    registry = ProcessRegistry()
    events = [{"type": "completion", "profile_home": home, "session_id": "proc_one", "started_at": started}
              for home, started in [("profile-a", 123), ("profile-b", 123), ("profile-a", 124)]]
    for event in events:
        claim = delivery.claim(registry, event, "tool-boundary")
        assert claim is not None
        assert not delivery.delivered(registry, event)
        assert delivery.acknowledge(registry, event, claim)
    assert all(delivery.delivered(registry, event) for event in events)


def test_watch_claims_are_per_event_and_do_not_consume_the_later_failed_exit():
    registry = ProcessRegistry()
    base = {"profile_home": "profile-a", "session_id": "proc_watch", "started_at": 123}
    first = {**base, "type": "watch_match", "event_id": "match-1"}
    second = {**base, "type": "watch_match", "event_id": "match-2"}
    completion = {**base, "type": "completion", "exit_code": 7}
    for event in (first, second, completion):
        token = delivery.claim(registry, event, "carrier")
        assert token is not None
        assert delivery.claim(registry, dict(event), "racing-fallback") is None
        assert delivery.acknowledge(registry, event, token)
    assert all(delivery.delivered(registry, event) for event in (first, second, completion))
    other_home = dict(first, profile_home="profile-b")
    assert delivery.claim(registry, other_home, "other-profile") is not None


def test_consumed_terminal_output_does_not_hide_an_unread_match():
    registry = ProcessRegistry()
    event = {"type": "watch_match", "session_id": "proc_observed", "started_at": 123,
             "event_id": "match-unread"}
    registry._completion_consumed.add(event["session_id"])
    token = delivery.claim(registry, event, "watch-fallback")
    assert token is not None
    assert delivery.release(registry, event, token)
    assert delivery.claim(registry, dict(event, type="completion"), "terminal-fallback") is None


def test_watch_reservation_routes_wakes_without_losing_foreign_or_finite_events(monkeypatch):
    from agent.completion_notices.awaiting import awaits_notification
    registry = ProcessRegistry()
    foreign = {"type": "watch_match", "session_id": "foreign"}
    finite = {"type": "completion", "session_id": "held"}
    wake = {"type": "hook_wake", "owner_task_id": "wake-owner"}
    delegation = {"type": "async_delegation"}
    for event in (foreign, finite, wake, delegation):
        registry.completion_queue.put(event)
    monkeypatch.setattr("terminal_backends.hosted_scope.event_visible", lambda evt: evt is not foreign)
    monkeypatch.setattr("gateway.session_finite.held_for_finite_turn", lambda sid: sid == "held")

    def reserve(earlier):
        assert awaits_notification(registry, {"wake-owner"})
        return False

    assert delivery.reserve_watch_events(registry, lambda evt: reserve) == [wake]
    assert list(registry.completion_queue.queue) == [foreign, finite, delegation]
    assert not awaits_notification(registry, {"wake-owner"})


def test_watch_reservation_prepares_outside_locks_and_restores_events_on_failure():
    registry = ProcessRegistry()
    event = {"type": "watch_match", "session_id": "proc_watch", "event_id": "match-1"}
    registry.completion_queue.put(event)
    def prepare(candidate):
        assert not registry.completion_routing_lock._is_owned()
        assert not registry.completion_queue.mutex.locked()
        def reserve(earlier):
            assert registry.completion_routing_lock._is_owned()
            assert not registry.completion_queue.mutex.locked()
            assert candidate is event and not earlier
            raise ValueError("reservation interrupted")
        return reserve
    import pytest
    with pytest.raises(ValueError, match="reservation interrupted"):
        delivery.reserve_watch_events(registry, prepare)
    assert list(registry.completion_queue.queue) == [event]
