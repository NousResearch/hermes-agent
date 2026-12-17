"""The private cua-driver daemon's ownership is an OS-held lock (#126364): held exactly while an owner process
lives, and the next start stops only daemons whose owner is gone, through their own verified socket."""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap

import pytest

from tools.computer_use import cua_backend_daemon as daemon

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX socket/flock ownership")

_HOLD = "import sys,time;from tools.computer_use.cua_backend_daemon import _owner_lock;" \
        "fd=_owner_lock(sys.argv[1],create=True);print('held' if fd is not None else 'none',flush=True);time.sleep(60)"
# A real socket daemon: serves until a client sends b"stop", then removes its socket and exits.
_SERVE = textwrap.dedent("""
    import os, socket, sys
    s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(); print('up', flush=True)
    while True:
        c, _ = s.accept()
        if c.recv(16) == b'stop':
            c.close(); os.unlink(sys.argv[1]); break
        c.close()
""")
# The driver's `stop --socket P` verb, over the real socket.
_DRIVER = "import socket,sys;c=socket.socket(socket.AF_UNIX);c.connect(sys.argv[3]);c.sendall(b'stop');c.close()"


@pytest.fixture
def private_tmp(monkeypatch):
    root = tempfile.mkdtemp(prefix="hc")  # short: AF_UNIX paths are capped near 104 bytes
    monkeypatch.setattr(tempfile, "tempdir", root)
    return root


def _spawn(code, *args):
    proc = subprocess.Popen([sys.executable, "-c", code, *args], stdout=subprocess.PIPE, text=True,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    proc.stdout.readline()
    return proc


def _driver(root, rc=None):
    path = os.path.join(root, "driver")
    with open(path, "w") as f:
        body = f"raise SystemExit({rc})" if rc is not None else _DRIVER
        f.write(f"#!{sys.executable}\n{body}\n")
    os.chmod(path, 0o700)
    return path


def _fds_on(path):
    target, found = os.stat(path), []
    for name in os.listdir("/dev/fd"):
        try:
            if os.path.samestat(os.fstat(int(name)), target):
                found.append(name)
        except OSError:
            pass
    return found


def test_owner_lock_is_held_exactly_while_an_owner_lives(private_tmp):
    owners = daemon._owner_dir()
    assert owners and daemon._owner_dir() == owners  # stable across starts
    os.chmod(owners, 0o755)
    assert daemon._owner_dir() is None  # not private: fail closed
    os.chmod(owners, 0o700)
    marker = os.path.join(owners, "a" * 12 + ".lock")
    holder = _spawn(_HOLD, marker)
    assert daemon._owner_lock(marker, create=False) is None  # live owner in another process
    holder.send_signal(signal.SIGKILL), holder.wait()
    fd = daemon._owner_lock(marker, create=False)
    assert fd is not None  # the OS freed it on death; no pid was read
    assert daemon._owner_lock(marker, create=False) is None  # same-process sibling open is refused too
    release_r, release_w = os.pipe()
    pid = os.fork()
    if pid == 0:  # the forked child shares the lock; it outlives the parent's close
        os.close(release_w)
        os.read(release_r, 1)  # EOF once the parent closes its end
        os._exit(0)
    os.close(fd)
    assert daemon._owner_lock(marker, create=False) is None
    os.close(release_w)
    os.waitpid(pid, 0)
    os.close(release_r)
    again = daemon._owner_lock(marker, create=False)
    assert again is not None
    os.close(again)
    link = os.path.join(owners, "b" * 12 + ".lock")
    os.symlink(marker, link)
    assert daemon._owner_lock(link, create=False) is None  # never through a symlink
    assert daemon._owner_lock(marker, create=True) is None  # an existing marker is never adopted


def test_next_start_stops_only_orphans_through_their_own_socket(private_tmp):
    owners, driver = daemon._owner_dir(), _driver(private_tmp)
    tokens = {name: name[0] * 12 for name in ("dead", "live", "fake")}
    sockets = {k: daemon._socket_for(t) for k, t in tokens.items()}
    markers = {k: os.path.join(owners, t + ".lock") for k, t in tokens.items()}
    servers = {k: _spawn(_SERVE, sockets[k]) for k in ("dead", "live")}
    with open(sockets["fake"], "w") as f:  # a plain file where a dead owner's socket would be: never touched
        f.write("not a socket")
    holders = {k: _spawn(_HOLD, markers[k]) for k in tokens}
    for k in ("dead", "fake"):
        holders[k].send_signal(signal.SIGKILL), holders[k].wait()
    try:
        daemon._reap_orphaned_daemons(driver, {}, owners)
        assert servers["dead"].wait(timeout=5) == 0
        assert not os.path.lexists(sockets["dead"]) and not os.path.exists(markers["dead"])
        assert servers["live"].poll() is None and os.path.exists(markers["live"])
        assert os.path.isfile(sockets["fake"]) and os.path.exists(markers["fake"])
        # A failed stop keeps the orphan's socket and marker for a later start to retry.
        retry = _spawn(_SERVE, daemon._socket_for("c" * 12))
        os.close(daemon._owner_lock(os.path.join(owners, "c" * 12 + ".lock"), create=True))
        daemon._reap_orphaned_daemons(_driver(private_tmp, rc=1), {}, owners)
        assert retry.poll() is None and os.path.exists(os.path.join(owners, "c" * 12 + ".lock"))
        with socket.socket(socket.AF_UNIX) as c:
            c.connect(daemon._socket_for("c" * 12)), c.sendall(b"stop")
        retry.wait(timeout=5)
    finally:
        for proc in (*servers.values(), *holders.values()):
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def test_stop_never_drops_ownership_of_a_daemon_still_listening(private_tmp):
    """Through the real stop(): a stubborn daemon (driver `stop` exits 0, keeps listening) keeps its socket and
    marker across repeated stop() calls, the lock is released with no fd leak, and the next start reaps it."""
    owners = daemon._owner_dir()
    owned, driver = [], _driver(private_tmp, rc=0)  # `stop` claims success, stops nothing
    for _ in range(2):
        d = daemon._EmbeddedCuaDaemon(driver, "unrestricted")
        d._command = driver
        d._take_ownership({})
        owned.append((d, _spawn(_SERVE, d.socket_path)))
    (stubborn, stubborn_srv), (late, late_srv) = owned
    late_srv.kill(), late_srv.wait(), late_srv.stdout.close()
    os.unlink(late.socket_path)  # a launch that never bound (yet): launchd may still bind it late
    try:
        stubborn._owns_runtime = stubborn._ever_ready = True  # a launched, ready daemon
        stubborn.stop()
        stubborn.stop()  # the startup-timeout path calls stop() twice
        late.stop()
        assert stubborn_srv.poll() is None and os.path.exists(stubborn.socket_path)
        assert os.path.exists(stubborn._owner_marker) and os.path.exists(late._owner_marker)
        for d in (stubborn, late):  # both locks released, no descriptor left on either marker
            assert d._owner_fd is None and not _fds_on(d._owner_marker)
            free = daemon._owner_lock(d._owner_marker, create=False)
            assert free is not None
            os.close(free)
        daemon._reap_orphaned_daemons(_driver(private_tmp), {}, owners)  # the next start, a driver that stops
        assert stubborn_srv.wait(timeout=5) == 0
        assert not os.path.lexists(stubborn.socket_path) and not os.path.exists(stubborn._owner_marker)
        assert os.path.exists(late._owner_marker)  # inside the late-bind grace: kept for a later reap
    finally:
        if stubborn_srv.poll() is None:
            stubborn_srv.kill()
        stubborn_srv.wait()
        stubborn_srv.stdout.close()
