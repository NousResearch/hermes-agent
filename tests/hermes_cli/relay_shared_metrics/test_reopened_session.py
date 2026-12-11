"""Regression coverage for metrics across core Relay session replacement."""

from hermes_cli.observability import relay_shared_metrics

pytest_plugins = ("tests.hermes_cli.test_relay_shared_metrics_runtime",)


def test_idle_metrics_session_binds_to_reopened_relay(direct_runtime):
    metrics = relay_shared_metrics._get_runtime()
    assert metrics is not None
    event = {"session_id": "reopen-idle"}
    before = metrics.ensure_session(event)
    assert before is not None
    prior_relay = before.relay_session

    metrics.host.close_session(event)
    assert prior_relay.closing
    assert metrics.host.get_session("reopen-idle") is None

    metrics.record_client_active(event)
    after = metrics.ensure_session(event)
    assert after is not None
    assert after.relay_session is metrics.host.get_session("reopen-idle")
    assert after.relay_session is not prior_relay


def test_reopened_relay_does_not_reuse_old_task(direct_runtime):
    metrics = relay_shared_metrics._get_runtime()
    assert metrics is not None
    old_event = {"session_id": "reopen-task", "task_id": "reused-task", "turn_id": "old-turn"}
    old_task = metrics.start_task(old_event)
    assert old_task is not None
    metrics.host.close_session(old_event)

    new_event = {**old_event, "turn_id": "new-turn"}
    new_task = metrics.start_task(new_event)
    assert new_task is not None
    assert new_task is not old_task
    assert metrics.start_task(old_event) is None
    assert metrics.start_task(new_event) is new_task
