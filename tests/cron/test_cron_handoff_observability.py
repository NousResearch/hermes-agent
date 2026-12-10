"""Observability must not change external cron handoff ownership."""

import json
import logging
import re
from contextlib import nullcontext
from unittest.mock import Mock

import pytest


def _launch_fixture(tmp_path, monkeypatch, *, ack_at, no_agent=False):
    from cron import scheduler
    from gateway.systemd_scope import GatewayChildDispatch

    execution_id = "synthetic-execution"
    job_id = "synthetic-job"

    ack = (
        tmp_path / "cron" / "external-workers"
        / f"{execution_id}.ready"
    )

    monkeypatch.setattr(
        scheduler, "_get_hermes_home", lambda: tmp_path
    )
    monkeypatch.setattr(
        scheduler, "load_config_readonly", dict
    )
    monkeypatch.setattr(
        scheduler, "_fire_secret_scope", nullcontext
    )
    monkeypatch.setattr(
        "terminal_backends.local.build_subprocess_env",
        lambda **kw: {"PATH": "/usr/bin"},
    )
    monkeypatch.setattr(
        "terminal_backends.local.strip_launch_profile_env",
        lambda env: env,
    )
    monkeypatch.setattr(
        "gateway.systemd_scope.restart_safe_gateway_child_argv",
        lambda command, **kw: GatewayChildDispatch(
            "scoped", ["scope", "--", *command]
        ),
    )

    handoff = Mock(return_value={
        "id": execution_id,
        "handoff_pending": 1,
    })
    monkeypatch.setattr(
        scheduler, "mark_execution_handoff_pending", handoff
    )

    # Observability must not add ledger reads to the launcher.
    ledger = Mock(side_effect=AssertionError(
        "Unexpected launcher ledger read"
    ))
    monkeypatch.setattr(scheduler, "get_execution", ledger)

    waiter = Mock(return_value=True)
    monkeypatch.setattr(
        scheduler, "_wait_for_external_cron_worker", waiter
    )

    record_worker = Mock()
    monkeypatch.setattr(
        scheduler, "_record_external_cron_worker", record_worker
    )

    process = Mock()
    process.pid = 999
    process.poll.return_value = None

    popen = Mock(return_value=process)
    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)

    # Avoid modifying the shared time module globally.
    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds
            if (
                ack_at is not None
                and self.now >= ack_at
                and not ack.exists()
            ):
                ack.write_text(json.dumps({
                    "pid": 4321,
                    "execution_id": execution_id,
                }), encoding="utf-8")

    clock = Clock()
    monkeypatch.setattr(scheduler, "time", clock)
    monkeypatch.setattr(
        scheduler, "_restart_safe_waiter_job_ids", set()
    )

    job = {
        "id": job_id,
        "execution_id": execution_id,
        "prompt": "Synthetic fixture",
        "no_agent": no_agent,
    }

    assert scheduler._launch_external_cron_worker(job)
    handoff.assert_called_once_with(execution_id)
    popen.assert_called_once()
    waiter.assert_called_once()
    ledger.assert_not_called()

    assert waiter.call_args.args == (process,)
    assert (
        waiter.call_args.kwargs["execution_id"] == execution_id
    )

    return scheduler, clock, record_worker, execution_id


@pytest.mark.parametrize("no_agent", [False, True])
def test_acknowledged_handoff_reports_observation_latency(
    tmp_path, monkeypatch, caplog, no_agent
):
    with caplog.at_level(logging.INFO, logger="cron.scheduler"):
        _, _, worker, execution_id = _launch_fixture(
            tmp_path, monkeypatch, ack_at=12.0, no_agent=no_agent
        )

    worker.assert_called_once_with(
        "synthetic-job", 4321, scope_isolated=True,
        executes_in_worker=no_agent,
    )

    records = [
        r for r in caplog.records
        if "handed to external worker" in r.getMessage()
        and execution_id in r.getMessage()
    ]
    assert len(records) == 1

    work = "worker" if no_agent else "gateway (a restart ends this fire)"
    assert f"work={work}" in records[0].getMessage()

    match = re.search(
        r"ack_observed_ms=(\d+)", records[0].getMessage()
    )
    assert match, "Missing acknowledgement observation latency"
    assert int(match.group(1)) == pytest.approx(12000, abs=51)


def test_elapsed_ack_window_is_pending_not_failed(
    tmp_path, monkeypatch, caplog
):
    with caplog.at_level(logging.INFO, logger="cron.scheduler"):
        scheduler, clock, worker, execution_id = _launch_fixture(
            tmp_path, monkeypatch, ack_at=None
        )

    worker.assert_not_called()

    assert clock.now == pytest.approx(
        scheduler.HANDOFF_ADOPTION_GRACE_SECONDS,
        abs=0.051,
    )

    records = [
        r for r in caplog.records
        if "did not acknowledge" in r.getMessage()
    ]

    assert len(records) == 1
    record = records[0]

    assert record.levelno == logging.INFO, "Pending acknowledgement should be INFO"
    assert "handoff pending" in record.getMessage()
    assert execution_id in record.getMessage()
    assert "dispatch=scoped" in record.getMessage()
