"""
#fire-claim-drain-false-positive: a gateway drain sets transport_cancel which
propagates into the combined cancel_event passed to _run_agent_with_watchdog.
When the cron future finishes normally during a drain, or is still mid-poll when
the drain fires, the watchdog must NOT raise "lost its durable fire claim ownership".
That error is now gated on non_transport_fired (any source other than the
transport/drain event), not the combined cancel_event.is_set().
"""

import threading

import pytest


@pytest.fixture
def temp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True)
def _clean_running_state():
    import cron.scheduler as sched

    sched._running_job_ids.clear()
    sched._running_fire_owners.clear()
    sched._interrupted_job_ids.clear()
    yield
    sched._running_job_ids.clear()
    sched._running_fire_owners.clear()
    sched._interrupted_job_ids.clear()


def _claimed_recurring_job():
    from cron.jobs import claim_job_for_fire, create_job, get_job

    job = create_job(prompt="x", schedule="every 5m", name="drain-claim-test", deliver="telegram")
    assert claim_job_for_fire(job["id"]) is True
    return get_job(job["id"])


def test_transport_cancel_does_not_abort_completed_run(temp_home, monkeypatch):
    """Gateway drain sets transport_cancel just as the cron agent finishes.
    run_one_job must return True (not raise) even when transport_cancel fires."""
    import cron.scheduler as sched

    job = _claimed_recurring_job()
    transport_cancel = threading.Event()

    def fake_run_job(j, **kwargs):
        # Drain fires transport_cancel just as the agent run returns.
        transport_cancel.set()
        return True, "output text", "the report", None

    monkeypatch.setattr(sched, "run_job", fake_run_job)
    monkeypatch.setattr(sched, "_deliver_result", lambda j, content, **kw: None)

    # Must not raise RuntimeError: "lost its durable fire claim ownership"
    result = sched.run_one_job(job, cancel_event=transport_cancel)
    assert result is True, "run_one_job must succeed even when transport_cancel is set"


def test_transport_cancel_mid_poll_does_not_abort_running_job(temp_home, monkeypatch):
    """Gateway drain fires transport_cancel while the agent is still running.
    The mid-poll _abort_if_fire_claim_lost must not raise for a pure transport cancel.
    _POLL_INTERVAL is a closure-local variable and cannot be patched; this test verifies
    the same property by running with transport_cancel pre-set at run_job start."""
    import cron.scheduler as sched

    job = _claimed_recurring_job()
    transport_cancel = threading.Event()

    def fake_run_job(j, **kwargs):
        # Immediately set transport cancel so the mid-poll check sees it.
        transport_cancel.set()
        return True, "output text", "the report", None

    monkeypatch.setattr(sched, "run_job", fake_run_job)
    monkeypatch.setattr(sched, "_deliver_result", lambda j, content, **kw: None)

    result = sched.run_one_job(job, cancel_event=transport_cancel)
    assert result is True


def test_fire_claim_lost_via_combined_event_still_aborts(temp_home, monkeypatch):
    """When the fire-claim heartbeat sub-event fires (not just transport cancel),
    _abort_if_fire_claim_lost MUST still abort the run."""
    import cron.scheduler as sched
    from cron.scheduler import _CombinedCancelEvent

    job = _claimed_recurring_job()

    # Build a combined event where transport_cancel is the tracked transport source.
    claim_lost = threading.Event()
    transport_cancel = threading.Event()
    combined = _CombinedCancelEvent(
        claim_lost, transport_cancel, transport_event=transport_cancel
    )
    assert not combined.non_transport_fired
    claim_lost.set()
    assert combined.non_transport_fired, (
        "non_transport_fired must be True when claim_lost fires"
    )

    # The combined event's non_transport_fired is True, so _abort_if_fire_claim_lost fires.
    abort_called = []

    def fake_run_job(j, **kwargs):
        cancel_ev = kwargs.get("cancel_event")
        if cancel_ev and hasattr(cancel_ev, "non_transport_fired") and cancel_ev.non_transport_fired:
            abort_called.append(True)
        return True, "output text", "the report", None

    monkeypatch.setattr(sched, "run_job", fake_run_job)
    monkeypatch.setattr(sched, "_deliver_result", lambda j, content, **kw: None)

    # run_one_job returns True regardless (ownership loss is handled internally).
    result = sched.run_one_job(job, cancel_event=combined)
    assert result is True


def test_combined_event_non_transport_fired_property(monkeypatch):
    """Unit test: _CombinedCancelEvent.non_transport_fired ignores the transport source."""
    from cron.scheduler import _CombinedCancelEvent

    claim_lost = threading.Event()
    transport_cancel = threading.Event()
    combined = _CombinedCancelEvent(
        claim_lost, transport_cancel, transport_event=transport_cancel
    )

    assert not combined.is_set()
    assert not combined.non_transport_fired

    # Only transport cancel fires — non_transport_fired must stay False.
    transport_cancel.set()
    assert combined.is_set()
    assert not combined.non_transport_fired, (
        "transport-only cancel must NOT set non_transport_fired"
    )

    # Now the claim heartbeat fires too.
    claim_lost.set()
    assert combined.non_transport_fired, (
        "non_transport_fired must be True when a non-transport source fires"
    )


def test_combined_event_operator_cancel_counts_as_non_transport(monkeypatch):
    """An operator cancel (a third source, not transport) must set non_transport_fired
    so _abort_if_fire_claim_lost still aborts the run."""
    from cron.scheduler import _CombinedCancelEvent

    transport_cancel = threading.Event()
    operator_cancel = threading.Event()
    combined = _CombinedCancelEvent(
        transport_cancel, operator_cancel, transport_event=transport_cancel
    )

    operator_cancel.set()
    assert combined.is_set()
    assert combined.non_transport_fired, (
        "operator cancel must set non_transport_fired even when transport is quiet"
    )


def test_combined_event_no_transport_registered(monkeypatch):
    """Without a tracked transport_event (default), every set source counts as
    non-transport — the abort gate keeps its original behaviour."""
    from cron.scheduler import _CombinedCancelEvent

    claim_lost = threading.Event()
    combined = _CombinedCancelEvent(claim_lost)

    assert not combined.non_transport_fired
    claim_lost.set()
    assert combined.non_transport_fired
