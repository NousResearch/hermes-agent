"""The ``--replace`` takeover must name its victim and itself at INFO *before* it signals, because
the incumbent dies with no exit path of its own (SIGTERM into a saturated cgroup, then a SIGKILL
escalation). Without that line an in-product replace is indistinguishable, from the outside, from a
SIGBUS.
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
from unittest.mock import MagicMock

import pytest

from gateway import run_bootstrap


class _Collect(logging.Handler):
    def __init__(self, sink):
        super().__init__(level=logging.DEBUG)
        self.sink = sink

    def emit(self, record):
        self.sink.append(record.getMessage())


@pytest.fixture
def replaced_gateway(monkeypatch, tmp_path):
    """Drive ``_start_gateway_replace_existing_instance`` against fakes, recording event order."""
    from gateway import run as gateway_run
    from gateway import status as gateway_status
    from gateway import status_scoped_locks

    events: list[tuple] = []
    killer = 4242

    monkeypatch.setattr(gateway_run, "_replace_target_belongs_to_other_profile", lambda pid: False)
    monkeypatch.setattr(gateway_run, "_clear_takeover_marker_quiet", lambda *a, **k: None)
    monkeypatch.setattr(gateway_run, "get_hermes_home", lambda: tmp_path)

    async def _exits_at_once(pid, *args, **kwargs):
        events.append(("wait_exit", pid))
        return True

    monkeypatch.setattr(gateway_run, "_wait_for_pid_exit", _exits_at_once)
    monkeypatch.setattr(gateway_status, "get_process_start_time", lambda pid: 100.0)
    monkeypatch.setattr(gateway_status, "write_takeover_marker",
                        lambda pid: events.append(("takeover_marker", pid)))
    monkeypatch.setattr(gateway_status, "_snapshot_gateway_children", lambda pid: [])
    monkeypatch.setattr(gateway_status, "remove_pid_file", lambda *a, **k: None)
    monkeypatch.setattr(gateway_status, "reap_gateway_children", lambda *a, **k: None)
    monkeypatch.setattr(status_scoped_locks, "release_all_scoped_locks", lambda *a, **k: 0)

    def _terminate(pid, *, force=False, expected_start_time=None):
        events.append(("terminate", pid, force))

    monkeypatch.setattr(gateway_status, "terminate_pid", _terminate)

    lines: list[str] = []
    collector = _Collect(lines)
    run_bootstrap.logger.addHandler(collector)
    monkeypatch.setattr(run_bootstrap.logger, "level", logging.INFO)
    # The container-stream echo goes through hermes_logging._safe_stderr(); capture it here so the
    # assertion sees the setup-time write as well.
    import hermes_logging

    echoed = io.StringIO()
    monkeypatch.setattr(hermes_logging, "_safe_stderr", lambda: echoed)
    try:
        verdict = asyncio.run(
            run_bootstrap._start_gateway_replace_existing_instance(killer, True))
    finally:
        run_bootstrap.logger.removeHandler(collector)
    return verdict, events, lines, killer, echoed.getvalue()


def test_replace_names_incumbent_and_killer_before_signalling(replaced_gateway):
    verdict, events, lines, killer, _echoed = replaced_gateway
    assert verdict is True, "the fake incumbent exited, so the replacement must proceed"

    marker = [line for line in lines if line.startswith("replace_force_kill ")]
    assert marker, f"no replace_force_kill line, got {lines}"
    assert re.fullmatch(rf"replace_force_kill incumbent={killer} by=\d+ purpose=gateway_replace",
                        marker[0]), marker[0]

    # The cause line lands before the first signal is sent: the victim can record nothing itself.
    terminate_at = next(i for i, event in enumerate(events) if event[0] == "terminate")
    assert events[terminate_at] == ("terminate", killer, False), events
    assert len(marker) == 1, f"the takeover must name itself exactly once, got {marker}"


def test_replace_log_is_a_single_greppable_line_on_the_container_stream(replaced_gateway):
    """Loki/LogQL greps free text: ``key=value`` fields on one line, at WARNING, and echoed to
    stderr so it reaches the container stream (kubelet → Loki) even though it fires before
    configure_logging installs the stderr handler."""
    _, _, lines, killer, echoed = replaced_gateway
    line = next(line for line in lines if line.startswith("replace_force_kill "))
    assert "\n" not in line
    assert f"incumbent={killer}" in line
    assert re.search(r"by=\d+", line)
    assert "purpose=gateway_replace" in line

    assert echoed.splitlines() == [line], f"the container-stream echo is missing or differs: {echoed!r}"


def test_replace_is_not_logged_when_it_refuses_the_target(monkeypatch):
    """An ownership refusal never signals, so it must not claim a kill it did not make."""
    from gateway import run as gateway_run

    monkeypatch.setattr(gateway_run, "_replace_target_belongs_to_other_profile", lambda pid: True)
    from gateway import status as gateway_status
    monkeypatch.setattr(gateway_status, "write_runtime_status", lambda *a, **k: None)
    monkeypatch.setattr(gateway_status, "_get_process_hermes_home", lambda: "/tmp/other")

    lines: list[str] = []
    collector = _Collect(lines)
    run_bootstrap.logger.addHandler(collector)
    try:
        verdict = asyncio.run(run_bootstrap._start_gateway_replace_existing_instance(4242, True))
    finally:
        run_bootstrap.logger.removeHandler(collector)
    assert verdict is False
    assert not [line for line in lines if line.startswith("replace_force_kill ")], lines
