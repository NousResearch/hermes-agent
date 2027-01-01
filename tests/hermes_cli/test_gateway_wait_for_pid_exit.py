from agent import deadline as agent_deadline
from hermes_cli import gateway as gateway_cli


def _record_pid_checks(monkeypatch, events, alive_checks):
    def _pid_exists(pid):
        events.append("check")
        return alive_checks is None or events.count("check") <= alive_checks

    monkeypatch.setattr("gateway.status._pid_exists", _pid_exists)


def test_slow_progress_past_the_deadline_is_followed_by_a_check(fake_clock, monkeypatch):
    fake_clock.install(agent_deadline)
    events = []
    _record_pid_checks(monkeypatch, events, alive_checks=1)

    def slow_progress():
        events.append("progress")
        fake_clock.advance(5.0)

    assert gateway_cli._wait_for_pid_exit(4242, 1.0, on_progress=slow_progress) is True
    assert events == ["check", "progress", "check"]


def test_progress_runs_once_per_sleep_and_never_after_the_final_check(fake_clock, monkeypatch):
    fake_clock.install(agent_deadline)
    events = []
    _record_pid_checks(monkeypatch, events, alive_checks=None)

    assert gateway_cli._wait_for_pid_exit(4242, 1.0, on_progress=lambda: events.append("progress")) is False
    assert events == ["check", "progress", "check", "progress", "check"]
    assert sum(fake_clock.sleep_calls) == 1.0
