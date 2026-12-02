"""A daemon the client started and that exits later is collected, not left a zombie of its launcher."""
from pathlib import Path
import sys
import time

import pytest

from tests.waiting import wait_until


def _state(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
    except FileNotFoundError:
        return None


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike  # stub interpreter exits at once; its status is collected by the launcher
def test_daemon_that_exits_after_launch_is_not_left_a_zombie(tmp_path, monkeypatch):
    # ``ensure`` polls the child only while it waits for readiness. A daemon that exits afterwards (an
    # --idle-exit gateway, or one that finds the owner already running) must still be waited for, or it
    # stays a zombie for as long as the launching worker lives (observed: ``hermes_cli.kanban_worker_client``).
    from hermes_cli import gateway_runtime_start as start
    home = tmp_path / 'home'
    home.mkdir(mode=0o700)
    executable = tmp_path / 'owned-interpreter'
    executable.write_text('#!' + sys.executable + '\nimport time\ntime.sleep(0.3)\n', encoding='utf-8')
    executable.chmod(0o700)
    monkeypatch.setattr(sys, 'executable', str(executable))
    child = start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 5)
    # The launcher never calls wait() or poll() on it, as ensure does not once the gateway is ready.
    wait_until(lambda: _state(child.pid) is None, timeout=10, what='exited daemon left the process table')
    assert child.returncode == 0  # the status was collected by the reaper, and poll() still reports it
