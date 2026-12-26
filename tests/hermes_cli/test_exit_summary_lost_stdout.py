"""The classic CLI's exit summary must not turn a lost stdout into a crash.

Closing the terminal tab of a running ``hermes`` chat SIGHUPs it; the graceful unwind then prints
the exit summary into a tty whose other end is gone (EIO). A one-shot ``hermes chat -q … | head``
prints it into a pipe whose reader left (EPIPE). Either OSError used to escape ``cmd_chat``: the
exit-metrics excepthook stamped the run ``exit_kind=crash crash_class=os_error`` (the top crash
class for ``process_kind=cli``), the process exited 120 instead of 0 / the turn's exit code, and the
piped case printed a traceback into the user's terminal.

Each case runs in a child process with the real ``HermesCLI._print_exit_summary``, the real
exit-marker excepthook and atexit stamp, and the real interpreter shutdown flush.
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")  # pty + SIGPIPE-less pipe semantics

_REPO = str(Path(__file__).resolve().parents[2])

_CHILD = textwrap.dedent("""
    import atexit, os, sys
    from datetime import datetime
    sys.path.insert(0, {repo!r})
    from cli import HermesCLI
    from hermes_cli.observability import shared_metrics_process as smp

    marker = {marker!r}
    smp._STATE.update(path=__import__("pathlib").Path(marker), record={{"kind": "cli", "pid": os.getpid(), "state": "running"}})
    smp._write_marker(smp._STATE["path"], smp._STATE["record"])
    sys.excepthook = smp._excepthook(sys.excepthook)  # as begin_process("cli") installs them
    atexit.register(smp.stamp_exit, "clean")

    if {mode!r} == "tty":
        import pty
        master, slave = pty.openpty()
        os.dup2(slave, 1)
        os.close(slave)
        os.close(master)  # the terminal window closed
        sys.stdout = open(1, "w", encoding="utf-8", closefd=False, buffering=1)
    else:
        read_end, write_end = os.pipe()
        os.dup2(write_end, 1)
        os.close(write_end)
        os.close(read_end)  # `| head` exited
        sys.stdout = open(1, "w", encoding="utf-8", closefd=False, buffering=65536)  # block-buffered

    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "20261225_000001_abc123"
    cli.conversation_history = [{{"role": "user", "content": "hi"}}, {{"role": "assistant", "content": "hello"}}]
    cli.agent = None
    cli._session_db = None
    cli.session_start = datetime.now()
    cli._print_exit_summary(clear_screen=False)
""")


@pytest.mark.parametrize("mode", ["tty", "pipe"])
def test_lost_stdout_during_exit_summary_is_a_clean_exit(tmp_path, mode):
    marker = tmp_path / "cli-1.json"
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(tmp_path / "hh"), "PATH": "/usr/bin:/bin",
           "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", _CHILD.format(repo=_REPO, marker=str(marker), mode=mode)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        env=env, cwd=_REPO, timeout=120, encoding="utf-8", errors="replace", check=False,
    )
    record = json.loads(marker.read_text(encoding="utf-8"))
    assert (record["state"], record.get("crash_class")) == ("clean", "none"), done.stderr
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr and "Exception ignored" not in done.stderr, done.stderr


def test_other_os_errors_still_raise(monkeypatch):
    """Only a gone reader is dropped: a full disk behind stdout is still a crash."""
    import errno

    import cli as cli_mod

    class FakeCLI:
        conversation_history = []

    def _full_disk(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("builtins.print", _full_disk)
    with pytest.raises(OSError) as raised:
        cli_mod.HermesCLI._print_exit_summary(FakeCLI(), clear_screen=False)
    assert raised.value.errno == errno.ENOSPC
