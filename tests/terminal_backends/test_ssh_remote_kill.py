"""A timed-out or interrupted SSH foreground command must die on the remote host.

Killing the local ``ssh`` client only closes the channel: sshd does not signal a session without a
pty, so a command that outlived its timeout or a /stop kept running on the host while the tool
reported it killed. The fake ``ssh`` below keeps exactly that contract: like sshd it runs the
remote command string through bash in a new session, which survives the client being killed.

Salvaged from #129667 (FroRaut).
"""

import os
import stat
import sys
import time
import uuid

import psutil
import pytest

from terminal_backends import ssh as ssh_env
from terminal_backends.environment import _EXECUTE_WAIT_BOUND_GRACE_S, BaseEnvironment
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("posix")

_FAKE_SSH = """#!{python} -S
import os, sys
args = sys.argv[1:]
if "-O" in args:  # control-master commands (``-O exit``)
    sys.exit(0)
while args and args[0].startswith("-"):
    if args[0] == "--":
        args = args[1:]
        break
    args = args[2:]  # every other option ssh gets here takes a value
remote = " ".join(args[1:])  # drop user@host; ssh joins the rest into one remote command string
delay = os.path.join(os.path.dirname(sys.argv[0]), "kill-delay")
if ".stop" in remote and os.path.exists(delay):  # a slow link: the kill's round trip takes this long
    import time
    time.sleep(float(open(delay).read()))
pid = os.fork()
if pid == 0:
    os.setsid()  # sshd runs each session's command as a new session
    os.execvp("bash", ["bash", "-c", remote])
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""


@pytest.fixture()
def env(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "ssh"
    fake.write_text(_FAKE_SSH.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    # The remote host is this host: skip the connection probe and file sync, and keep every
    # artifact (control socket, snapshot, PID records) in tmp_path.
    env = ssh_env.SSHEnvironment.__new__(ssh_env.SSHEnvironment)
    env.get_temp_dir = lambda: str(tmp_path)
    BaseEnvironment.__init__(env, cwd=str(tmp_path), timeout=60)
    env.host, env.user, env.port, env.key_path = "remote.example", "alice", 22, ""
    env.control_socket = tmp_path / "control.sock"
    env._sync_manager = None
    env._pending_remote_kills = []
    env._snapshot_ready = True  # sourcing a missing snapshot is a no-op; avoids a login shell
    return env


def _sleeping(marker):
    """Live ``sleep <marker>`` processes: the command itself, not a shell carrying it in argv."""
    found = []
    for p in psutil.process_iter(["cmdline"]):
        try:
            if p.info["cmdline"] == ["sleep", marker] and p.status() != psutil.STATUS_ZOMBIE:
                found.append(p)
        except psutil.Error:
            pass
    return found


@pytest.fixture()
def marker():
    # A sleep duration nothing else on the host uses; a survivor (a regression) still ends soon.
    marker = f"{20 + uuid.uuid4().int % 10}.{os.getpid()}{uuid.uuid4().int % 10000:04d}"
    yield marker
    for p in _sleeping(marker):
        p.kill()


def test_timed_out_command_dies_on_the_host_without_a_slow_link_delaying_the_timeout(env, marker, tmp_path):
    """The remote kill is a round trip, and the timeout path runs under a backstop that allows only
    ``_EXECUTE_WAIT_BOUND_GRACE_S`` past the timeout: a 3s kill must not make a 2s command return
    late, and the command must still die on the host."""
    (tmp_path / "bin" / "kill-delay").write_text("3")

    started = time.monotonic()
    result = env.execute(f"sleep {marker}", timeout=2)
    elapsed = time.monotonic() - started

    assert result["returncode"] == 124
    assert elapsed < 2 + _EXECUTE_WAIT_BOUND_GRACE_S, f"timed-out command returned after {elapsed:.2f}s"
    wait_until(lambda: not _sleeping(marker), timeout=10, what="the timed-out command to die on the host")


@pytest.mark.parametrize("kill", ["_kill_process", "_force_kill_process"])
def test_interrupt_and_hard_exit_kills_reach_the_remote_command(env, marker, kill):
    proc = env._run_bash(f"sleep {marker} | cat")
    wait_until(lambda: _sleeping(marker), timeout=10, what="the remote command to start")

    getattr(env, kill)(proc)

    wait_until(lambda: not _sleeping(marker), timeout=10, what=f"the remote command to die after {kill}")
