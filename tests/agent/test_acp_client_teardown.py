"""ACPClient teardown must reach the launcher's native descendants (#124835).

npm ACP launchers (Copilot CLI 1.0.88 live-reproduced) are wrappers that spawn a
platform-native executable as their child. A launcher-only TERM orphaned that worker,
and in a container whose PID 1 never reaps it the orphans accumulated (16 processes,
~2.6 GiB RSS in the report).
"""

import sys
import time

import psutil
import pytest

from agent.acp_client import ACPClient

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")

# Shape of the npm launcher: spawn a long-lived worker, print its pid, then either
# stay alive until signalled or (crash path) exit at once and orphan the worker.
_LAUNCHER = """\
import subprocess, sys, time
w = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
print(w.pid, flush=True)
if sys.argv[1] == "stay":
    while True:
        time.sleep(0.1)
"""


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


@pytest.mark.parametrize("mode", ["stay", "crash"])
def test_release_takes_the_launchers_native_worker_with_it(tmp_path, mode):
    """Live launcher (TERM path) and already-exited launcher (crash path) both leave
    no worker behind once the session process is released."""
    script = tmp_path / "fake_acp_launcher.py"
    script.write_text(_LAUNCHER, encoding="utf-8")
    client = ACPClient(acp_command=sys.executable, acp_args=[str(script), mode], acp_cwd=str(tmp_path))
    proc = client._spawn()  # the real session spawn path
    assert proc.stdout is not None
    worker_pid = int(proc.stdout.readline().strip())
    try:
        if mode == "crash":
            proc.wait(timeout=5)
        client._release_process(proc)
        deadline = time.monotonic() + 5
        while _alive(worker_pid) and time.monotonic() < deadline:
            time.sleep(0.05)  # health: allow HX013 -- polling for the worker's death is the behaviour under test
        assert not _alive(worker_pid), "the launcher's native worker survived session teardown"
    finally:
        if _alive(worker_pid):
            psutil.Process(worker_pid).kill()
        if proc.poll() is None:
            proc.kill()
