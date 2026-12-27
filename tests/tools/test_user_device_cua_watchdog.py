"""Exercise the device shell with a finite, noisy stand-in; no GUI or device required."""
import os
import signal
import subprocess
from contextlib import suppress
from types import SimpleNamespace

import pytest

from tests.waiting import wait_until
from tools.computer_use import cua_backend_device as device

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def driver(tmp_path):
    binary = tmp_path / "cua-driver"
    binary.write_text("""#!/bin/sh
case "$1" in
    status) test -f ready ;;
    serve)
        dd if=/dev/zero bs=65536 count=16 2>/dev/null
        dd if=/dev/zero bs=65536 count=16 >&2
        trap 'touch stopped; exit 0' TERM
        touch ready
        while :; do sleep 0.1; done ;;
    mcp) echo '{"id":2,"result":{"tools":[]}}' ;;
esac
""")
    binary.chmod(0o700)
    groups = []

    def execute(script, **kwargs):
        proc = subprocess.Popen(
            ["sh", "-c", script], cwd=tmp_path, start_new_session=True,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        groups.append(proc.pid)
        output, _ = proc.communicate(timeout=10)
        return {"returncode": proc.returncode, "output": output}

    try:
        yield device._DeviceCuaSession(lambda: SimpleNamespace(execute=execute), ".", "standard")
    finally:
        for group in groups:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


def test_no_unbounded_driver_log(driver, tmp_path):
    driver.start()
    assert (tmp_path / "ready").exists()
    assert sum(p.stat().st_size for p in tmp_path.glob("*.log")) < 65536


def test_failed_start_reports_bounded_status(driver, tmp_path):
    # Skip the retry delays, not the real shell redirection or error path.
    (tmp_path / "sleep").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "sleep").chmod(0o700)
    (tmp_path / "cua-driver").write_text("""#!/bin/sh
if [ "$1" = status ]; then
    printf '%0800d' 0
    echo 'cannot connect to test socket' >&2
fi
exit 1
""")
    with pytest.raises(RuntimeError, match="cannot connect to test socket") as exc:
        driver.start()
    assert len(str(exc.value)) < 500


def test_terminating_watchdog_stops_its_driver(driver, tmp_path):
    watchdog = subprocess.Popen(
        ["sh", "-c", driver._watched_serve()], cwd=tmp_path, start_new_session=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_until((tmp_path / "ready").exists, what="driver ready")
        watchdog.terminate()
        watchdog.wait(timeout=5)
        wait_until((tmp_path / "stopped").exists, timeout=3, what="driver stopped")
    finally:
        with suppress(ProcessLookupError):
            os.killpg(watchdog.pid, signal.SIGKILL)
        watchdog.wait(timeout=5)
