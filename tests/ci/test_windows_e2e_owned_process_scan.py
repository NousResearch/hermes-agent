"""The Windows E2E teardown scan must find a machine's gateway that took a reused PID.

``psutil.process_iter()`` keeps one ``Process`` per PID across calls, and that handle keeps the
create time it read first. When a process older than the machine exits and the machine's gateway
gets its PID between two scans, the cached handle reads as older than the machine, so the scan
skipped the gateway on every later call: it outlived the crash-cell teardown, held the profile's
``host-gateway.lock`` and failed the job's leftover checks (rc.4-v1.0.4, ``handoff_kills``).

Forcing a real PID reuse needs root (``ns_last_pid``), so the test leaves process_iter's cache in
the state a reuse leaves it: an entry for the live gateway's PID carrying an older process's
create time.
"""

from __future__ import annotations

import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from tests.e2e.core.windows import _helpers as H


@pytest.fixture
def gateway(tmp_path):
    root = tmp_path / "hermes-e2e-reuse"
    (root / "hermes").mkdir(parents=True)
    since = time.time() - 5.0
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(root / "gateway"), "run"],
                            cwd=root, stdin=subprocess.DEVNULL)
    try:
        yield SimpleNamespace(root=root, hermes_home=root / "hermes"), since, proc
    finally:
        proc.kill()
        proc.wait(timeout=30)
        psutil.process_iter.cache_clear()


def test_scan_finds_a_gateway_on_a_pid_process_iter_cached_for_an_older_process(gateway):
    home, since, proc = gateway
    assert [p.pid for p in H.owned_processes(home, since=since)] == [proc.pid]  # control: fresh cache

    list(psutil.process_iter())  # a scan before the reuse fills the cache, as kill_owned()/evidence() do
    stale = psutil.Process(proc.pid)
    stale._create_time = since - 60.0  # the process that held this PID before the gateway
    psutil._pmap[proc.pid] = stale

    assert [p.pid for p in H.owned_processes(home, since=since)] == [proc.pid]
