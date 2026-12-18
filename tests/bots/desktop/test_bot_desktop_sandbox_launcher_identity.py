"""The sandbox launcher is only ever signalled while its record still proves who it is.

``launcher.pid`` in the sandbox names a process *number*, and a container lives long enough for the kernel to
give that number to somebody else — a ``sleep`` from a smoke script, a docker-exec child. Answering "is the
launcher alive?" with ``kill -0`` and then sending ``kill -TERM -- -$pid`` reaches into that stranger's
session. These tests run the real bash against real processes (a plugin environment whose exec prefix is this
host, the same stand-in ``tests/browser/test_browser_sandbox_stop_identity.py`` uses), so the record format,
the ``/proc`` read and the kill all happen for real. The stand-in processes block SIGTERM, which then sits
pending in ``/proc/<pid>/status``: a delivered signal is observable without any timing involved, and a process
that was never signalled is proof in the same reading.
"""

import contextlib
import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

from bots.desktop import sandbox_host

pytestmark = pytest.mark.platforms("linux")

_SIGTERM_BIT = 1 << (int(signal.SIGTERM) - 1)

# Blocks SIGTERM (so a delivered one stays observable), starts one child that does the same, notes its pid,
# and waits. Neither command line mentions the profile dir: the pgrep backstop must not be what reaches them,
# so surviving it proves the group kill was withheld — and being taken down proves the gate still lets our own
# launcher through.
_STUB = textwrap.dedent("""\
    import signal, subprocess, sys, time
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    child = subprocess.Popen([sys.executable, "-c",
        "import signal, time; signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}); time.sleep(300)"])
    with open(sys.argv[1], "w") as fh:
        fh.write(str(child.pid))
    time.sleep(300)
    """)

_FOREIGN = ("import signal, time; signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}); "
            "print('ready', flush=True); time.sleep(300)")


class _LocalSandbox:
    """A plugin terminal environment whose exec prefix runs argv on this host."""

    def exec_prefix(self, *, user=None, interactive=True):
        return ["env"]


def _ticks(pid: int) -> int:
    """/proc/<pid>/stat field 22 — the kernel's own start time, in clock ticks."""
    return int(open(f"/proc/{pid}/stat", encoding="ascii").read().rsplit(") ", 1)[1].split()[19])


def _sigterm_pending(pid: int) -> bool:
    with open(f"/proc/{pid}/status", encoding="ascii") as fh:
        fields = dict(line.split(":", 1) for line in fh if ":" in line)
    return bool(int(fields["ShdPnd"].strip(), 16) & _SIGTERM_BIT)


def _kill(*pids: int) -> None:
    """SIGKILL from OUTSIDE the test's process subtree: the stub launchers are ``setsid``-detached on purpose
    (that is the shape of a real sandbox launcher), and the live-system guard rightly refuses ``os.kill`` on
    a process this test did not fork. ``/bin/kill`` is what a crashing container would use."""
    for pid in pids:
        subprocess.run(["kill", "-KILL", str(pid)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """``sandbox_host`` wired to this host as its sandbox; the profile dir and the host-side marker are real
    but private to the test (the marker lives under HERMES_HOME, which the home I/O guard keeps off-limits)."""
    from terminal_backends import streams

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    env = _LocalSandbox()
    rdir = tmp_path / "hermes-bot-desktop" / "default"
    rdir.mkdir(parents=True)
    # A real AF_UNIX socket, not a file standing in for one: the read gate asks `test -S`, exactly as it does
    # for Xvnc's rfb.sock. Bound in a short dir (the namespace path limit is 108 bytes, tmp_path is not) and
    # symlinked into the profile dir, which `test -S` follows.
    sockdir = Path(tempfile.mkdtemp(prefix="bdbd-"))
    with contextlib.closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as listener:
        listener.bind(str(sockdir / "rfb.sock"))
    (rdir / "rfb.sock").symlink_to(sockdir / "rfb.sock")
    monkeypatch.setattr(streams, "sandbox_temp_dir", lambda e: str(tmp_path))
    monkeypatch.setattr(sandbox_host, "_user_for", lambda e: None)
    yield env, rdir, tmp_path
    shutil.rmtree(sockdir, ignore_errors=True)
    for pid in _pids_under(tmp_path):
        _kill(pid)


def _pids_under(path) -> list[int]:
    out = subprocess.run(["pgrep", "-f", "--", f"{path}/"], capture_output=True, text=True, check=False)
    me = os.getpid()
    return [int(p) for p in out.stdout.split() if p.strip().isdigit() and int(p) != me]


def _spawn_bootstrap(rdir, tmp_path, monkeypatch, identity_sh=None) -> tuple[int, int]:
    """Run the module's OWN spawn text: the record has to come from production code, not from this test.
    ``identity_sh`` lets a case break the stamping to see what the launcher falls back to."""
    if identity_sh is not None:
        monkeypatch.setattr(sandbox_host, "_BD_IDENTITY_SH", identity_sh)
    launcher = rdir / "launcher.sh"
    launcher.write_text("#!/usr/bin/env bash\n"
                        f"exec {shlex.quote(sys.executable)} -c {shlex.quote(_STUB)} "
                        f"{shlex.quote(str(tmp_path / 'child.pid'))}\n", encoding="utf-8")
    launcher.chmod(0o755)
    outer = (f"cd {rdir} && setsid -f bash -c '{sandbox_host._spawn_sh()}' > launcher.log 2>&1 < /dev/null; "
             "for _ in $(seq 1 50); do [ -s launcher.pid ] && break; sleep 0.1; done; [ -s launcher.pid ]")
    proc = subprocess.run(["bash", "-c", outer], capture_output=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-400:]
    record = (rdir / "launcher.pid").read_text(encoding="utf-8").strip()
    pid = int(record.split()[0])
    deadline = time.time() + 10
    while not (tmp_path / "child.pid").exists() and time.time() < deadline:
        time.sleep(0.05)
    return pid, (int((tmp_path / "child.pid").read_text()) if (tmp_path / "child.pid").exists() else 0)


def _foreign() -> subprocess.Popen:
    """An unrelated live process in its own session, with nothing in its command line but its interpreter:
    nothing connects it to the screen except the number it happens to hold."""
    job = subprocess.Popen([sys.executable, "-c", _FOREIGN], stdout=subprocess.PIPE, text=True)
    assert job.stdout is not None and job.stdout.readline().strip() == "ready"
    return job


def _record(rdir, text: str) -> None:
    (rdir / "launcher.pid").write_text(text, encoding="utf-8")


# ── the write side ──────────────────────────────────────────────────────────────────────────────────


def test_the_record_carries_a_birth_the_kernel_agrees_with(sandbox, monkeypatch):
    """launcher.pid is ``<pid> <birth>``, the stamp being /proc's field 22 in seconds — boot-relative like the
    host path's, and the only thing a kill may be judged against."""
    _env, rdir, tmp_path = sandbox
    pid, _child = _spawn_bootstrap(rdir, tmp_path, monkeypatch)
    pid_s, _, born_s = (rdir / "launcher.pid").read_text(encoding="utf-8").strip().partition(" ")
    assert pid_s == str(pid), "the record names the session leader, which is what stop() signals"
    assert os.getpgid(pid) == pid
    assert abs(float(born_s) - _ticks(pid) / os.sysconf("SC_CLK_TCK")) < sandbox_host._BIRTH_SLACK_S


def test_a_launcher_without_a_readable_proc_falls_back_to_the_unproven_line(sandbox, monkeypatch):
    """The one fallback stays the old single-number format: the screen keeps publishing (a stamping failure
    must not cost a working desktop) and it authorises no kill — which is what the next two cases pin."""
    _env, rdir, tmp_path = sandbox
    broken = sandbox_host._BD_IDENTITY_SH.replace('t=$(_bd_ticks "$1") || return 1', 'return 1')
    assert broken != sandbox_host._BD_IDENTITY_SH, "the helper text changed shape; this case must follow it"
    _spawn_bootstrap(rdir, tmp_path, monkeypatch, identity_sh=broken)
    assert (rdir / "launcher.pid").read_text(encoding="utf-8").strip().isdigit()


# ── the destruction gate ────────────────────────────────────────────────────────────────────────────


def test_stop_takes_down_the_launcher_it_identified_and_its_whole_group(sandbox, monkeypatch):
    """The gate is not a refusal: an identified launcher IS signalled, group-wide, so the desktop's children
    go with it — the shape a real stop has to keep."""
    env, rdir, tmp_path = sandbox
    pid, child = _spawn_bootstrap(rdir, tmp_path, monkeypatch)
    assert child, "the stub launcher did not report its child"
    assert sandbox_host.stop(env, "default") is True
    assert _sigterm_pending(pid), "our own launcher escaped the stop"
    assert _sigterm_pending(child), "the group kill did not reach the launcher's child"


def test_a_recycled_pid_the_record_cannot_vouch_for_is_never_signalled(sandbox):
    """THE regression. A stranger holds the launcher's old number, and the record's birth is the previous
    holder's: ``kill -0`` is happy and the stranger is not ours. Before the stamp existed this line was red —
    stop() read the live pid, saw no reason to doubt it, and sent ``kill -TERM -- -<pid>`` into a session that
    belonged to somebody else."""
    env, rdir, _tmp = sandbox
    job = _foreign()
    try:
        hz = os.sysconf("SC_CLK_TCK")
        _record(rdir, f"{job.pid} {(_ticks(job.pid) + 3 * hz) / hz:.2f}\n")
        sandbox_host.stop(env, "default")
        assert not _sigterm_pending(job.pid), "an unrelated process on the launcher's pid was signalled"
    finally:
        job.kill()
        job.wait()


def test_a_single_component_record_from_before_the_stamp_is_not_a_kill_authorisation(sandbox):
    """Backward compatibility in the destructive direction: records the old code wrote stay alive — they are
    read, they keep the screen visible — but being unproven they hand out no kill. The socket/pgrep backstop
    does the work instead, and by construction cannot touch this stranger."""
    env, rdir, _tmp = sandbox
    job = _foreign()
    try:
        _record(rdir, f"{job.pid}\n")
        sandbox_host.stop(env, "default")
        assert not _sigterm_pending(job.pid), "a pre-identity record was allowed to kill an unrelated pid"
    finally:
        job.kill()
        job.wait()


def test_the_birth_tolerance_forgives_stamp_slop_not_a_recycled_pid(sandbox):
    """One kernel counter read twice, so the stamp's own formatting is the only slop the slack has to cover —
    while a recycled pid's true birth sits seconds to hours away. A record just inside the tolerance identifies
    (and is killed), just outside does not."""
    env, rdir, _tmp = sandbox
    hz = os.sysconf("SC_CLK_TCK")
    for drift_ticks, killed in ((0, True), (int(0.4 * hz), True), (int(3 * hz), False)):
        job = _foreign()
        try:
            _record(rdir, f"{job.pid} {(_ticks(job.pid) + drift_ticks) / hz:.2f}\n")
            sandbox_host.stop(env, "default")
            assert _sigterm_pending(job.pid) is killed, f"drift {drift_ticks / hz}s: expected kill={killed}"
        finally:
            job.kill()
            job.wait()


def test_a_birth_that_cannot_be_a_start_time_proves_nothing(sandbox):
    """Malformed stamps fail safe rather than loose: a birth without a decimal part, or an absurd one, is not
    close to anything, so the record yields no kill authorisation. The shape the container can get if a future
    writer changes units — and the direction that must never be "ours"."""
    env, rdir, _tmp = sandbox
    job = _foreign()
    try:
        for born in ("1", "99999999999.00", "0.0"):
            _record(rdir, f"{job.pid} {born}\n")
            sandbox_host.stop(env, "default")
            assert not _sigterm_pending(job.pid), f"the record {born!r} authorised a kill"
    finally:
        job.kill()
        job.wait()


@pytest.mark.parametrize("born, needle", (
    (None, "before the stamp existed"),   # the legacy one-component record
    ("far", "recycled"),                  # a stamped record that /proc contradicts
))
def test_a_refused_kill_is_said_out_loud(sandbox, caplog, born, needle):
    """Both refusals must be visible: a screen that stays up because the record could not be trusted looks
    just like a stop that did nothing, and the one is the rule working while the other is a bug worth
    chasing."""
    env, rdir, _tmp = sandbox
    job = _foreign()
    try:
        if born is None:
            _record(rdir, f"{job.pid}\n")
        else:
            hz = os.sysconf("SC_CLK_TCK")
            _record(rdir, f"{job.pid} {(_ticks(job.pid) + 3 * hz) / hz:.2f}\n")
        with caplog.at_level(logging.INFO, logger="bots.desktop.sandbox_host"):
            sandbox_host.stop(env, "default")
        assert not _sigterm_pending(job.pid)
        assert any(needle in rec.getMessage() for rec in caplog.records), \
            f"declining to kill a stranger ({born}) left no trace in the log"
    finally:
        job.kill()
        job.wait()


# ── the read gate ───────────────────────────────────────────────────────────────────────────────────


def test_published_env_still_reads_a_screen_the_record_cannot_name(sandbox):
    """An unproven record is not evidence the screen is gone: a legacy launcher keeps publishing exactly as
    before the stamp existed. The lesson this gate carries: a desktop read as absent costs the agent a screen
    that works."""
    env, rdir, _tmp = sandbox
    job = _foreign()
    try:
        _record(rdir, f"{job.pid}\n")
        (rdir / "env").write_text("DISPLAY=:20\nXAUTHORITY=/x\n", encoding="utf-8")
        assert sandbox_host.published_env(env, "default")["DISPLAY"] == ":20"
    finally:
        job.kill()
        job.wait()


def test_a_recycled_pid_is_not_a_screen(sandbox):
    """The other direction of the same evidence: a live pid that is demonstrably not ours, next to a leftover
    socket, is a dead screen — not a desktop to hand the agent's browser."""
    env, rdir, _tmp = sandbox
    job = _foreign()
    try:
        hz = os.sysconf("SC_CLK_TCK")
        _record(rdir, f"{job.pid} {(_ticks(job.pid) + 3 * hz) / hz:.2f}\n")
        (rdir / "env").write_text("DISPLAY=:20\nXAUTHORITY=/x\n", encoding="utf-8")
        assert sandbox_host.published_env(env, "default") == {}
    finally:
        job.kill()
        job.wait()


def test_the_verdict_reads_back_the_record_the_launcher_wrote(sandbox, monkeypatch):
    """Write side and read side on one real process, both in production code."""
    _env, rdir, tmp_path = sandbox
    pid, _child = _spawn_bootstrap(rdir, tmp_path, monkeypatch)
    try:
        out = subprocess.run(["bash", "-c", sandbox_host._verdict_sh(str(rdir))],
                             capture_output=True, check=True, timeout=15).stdout
        assert sandbox_host._read_verdict(out) == (f"ours {pid}", "")
    finally:
        _kill(pid)


def test_a_stamped_launcher_publishes_its_screen(sandbox, monkeypatch):
    """The read leg on a production-written record: the launcher stamped itself, the socket is there, and the
    agent's browser gets the display. A stamping bug shows up here and nowhere else — every reader would
    quietly answer "not running" for a screen that is up."""
    env, rdir, tmp_path = sandbox
    pid, _child = _spawn_bootstrap(rdir, tmp_path, monkeypatch)
    try:
        (rdir / "env").write_text("DISPLAY=:20\nXAUTHORITY=/tmp/x\n", encoding="utf-8")
        assert sandbox_host.published_env(env, "default") == {"DISPLAY": ":20", "XAUTHORITY": "/tmp/x"}
    finally:
        _kill(pid)


def test_the_identity_shell_carries_no_apostrophe():
    """The spawn embeds the helper text in ``setsid -f bash -c '<...>'``: one apostrophe would cut the
    launcher's own bootstrap in half, and only ever on the first start of a fresh container."""
    assert "'" not in sandbox_host._BD_IDENTITY_SH
    assert "'" not in sandbox_host._BD_SELF_RECORD_SH
