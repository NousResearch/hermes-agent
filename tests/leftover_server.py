"""A command that finishes and leaves a "server" holding its output pipes, for the surfaces that run user commands."""
import contextlib

import psutil

from tests.waiting import wait_until


@contextlib.contextmanager
def leftover_server(folder):
    """Yields ``(command, still_works)``. ``command`` prints ``last words`` and exits 0, leaving a process behind.
    ``still_works()`` makes that process log more than a pipe holds and waits until it got past that: it fails
    when the process was killed, when its pipe was closed, and when nobody reads the pipe."""
    go, served, pid = folder / "go", folder / "served", folder / "leftover.pid"
    server = f"while [ ! -e {go} ]; do sleep 0.1; done; head -c 300000 /dev/zero && echo ok > {served}; sleep 300"

    def still_works():
        go.touch()
        wait_until(served.exists, timeout=30, what="the process left running to log and go on")

    try:
        yield f"sh -c '{server}' & echo $! > {pid}; echo last words", still_works
    finally:
        with contextlib.suppress(psutil.NoSuchProcess, FileNotFoundError, ValueError):
            process = psutil.Process(int(pid.read_text()))
            for member in (*process.children(recursive=True), process):
                member.kill()
