"""Tests for hermes_cli.service_manager — the abstract ServiceManager
protocol, the detect_service_manager() entry point, and the host-side
adapter wrappers (Systemd / Launchd / Windows).

The s6 backend is added in Phase 3; its tests live alongside the
implementation in this same file once that phase ships.
"""
from __future__ import annotations

import subprocess

import pytest

from hermes_cli.service_manager import (
    S6ServiceManager,
)


# ---------------------------------------------------------------------------
# validate_profile_name
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# detect_service_manager
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# _s6_running — must work for unprivileged users, not just root
# ---------------------------------------------------------------------------








# ---------------------------------------------------------------------------
# Backend wrappers — kind + registration unsupported on hosts
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Lifecycle delegation — wrappers must call through to module-level fns
# ---------------------------------------------------------------------------








# ---------------------------------------------------------------------------
# get_service_manager factory
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# S6ServiceManager — unit tests against a tmp-path scandir (no real s6)
# ---------------------------------------------------------------------------


@pytest.fixture
def s6_scandir(tmp_path):
    """Empty scandir for the S6ServiceManager tests."""
    d = tmp_path / "service"
    d.mkdir()
    return d


@pytest.fixture
def fake_subprocess_run(monkeypatch: pytest.MonkeyPatch):
    """Capture subprocess.run calls + always return success. Lets the
    S6ServiceManager tests run on hosts that don't have s6-svc /
    s6-svscanctl installed.

    Records are normalized: leading ``/command/`` is stripped from
    cmd[0] so assertions can match on the bare s6-svc / s6-svstat /
    s6-svscanctl name regardless of whether the manager calls them
    via absolute path or bare name."""
    calls: list[list[str]] = []

    def _fake(cmd, **kw):
        import subprocess as _sp
        seq = list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)]
        if seq and seq[0].startswith("/command/"):
            seq[0] = seq[0][len("/command/"):]
        calls.append(seq)
        return _sp.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("subprocess.run", _fake)
    return calls


# ---------------------------------------------------------------------------
# _seed_supervise_skeleton — unit tests
# ---------------------------------------------------------------------------
#
# The skeleton helper pre-creates the dirs and FIFOs that s6-supervise
# would otherwise create as root mode 0700, locking out the
# unprivileged hermes user from every lifecycle op. These tests run
# against tmp_path and assert the produced layout — the live-container
# verification (against real s6-svc / s6-svstat) lives in
# tests/docker/test_s6_profile_gateway_integration.py.


@pytest.mark.platforms("linux")
def test_seed_supervise_skeleton_creates_expected_layout(tmp_path) -> None:
    """Verifies the dirs + FIFO the helper lays down."""
    import stat

    from hermes_cli.service_manager import _seed_supervise_skeleton

    svc_dir = tmp_path / "gateway-foo"
    svc_dir.mkdir()

    _seed_supervise_skeleton(svc_dir)

    # Top-level event/ — s6-svlisten1 event subscription dir.
    event = svc_dir / "event"
    assert event.is_dir(), "missing top-level event/"

    # supervise/ dir.
    supervise = svc_dir / "supervise"
    assert supervise.is_dir(), "missing supervise/"
    assert stat.S_IMODE(supervise.stat().st_mode) == 0o755

    # supervise/event/.
    supervise_event = supervise / "event"
    assert supervise_event.is_dir(), "missing supervise/event/"

    # supervise/control FIFO.
    control = supervise / "control"
    assert control.exists(), "missing supervise/control FIFO"
    assert stat.S_ISFIFO(control.stat().st_mode), (
        "supervise/control must be a FIFO"
    )
    assert stat.S_IMODE(control.stat().st_mode) == 0o660


@pytest.mark.platforms("linux")
def test_seed_supervise_skeleton_sets_setgid_on_event_dirs(tmp_path) -> None:
    """The event dirs carry setgid so s6-supervise's EEXIST path leaves them alone.

    Linux-only because the assertion is about what ``chmod`` does, and that
    differs by kernel: BSD (macOS) silently drops ``S_ISGID`` from a directory
    unless the caller is root or a member of the directory's group, so the same
    correct helper produces 01730 there. s6 only ever runs on Linux — inside
    s6-overlay's stage2 as root with umask 0 — so Linux is the host whose
    answer matters.
    """
    import stat

    from hermes_cli.service_manager import _seed_supervise_skeleton

    svc_dir = tmp_path / "gateway-foo"
    svc_dir.mkdir()

    _seed_supervise_skeleton(svc_dir)

    for rel in ("event", "supervise/event"):
        mode = stat.S_IMODE((svc_dir / rel).stat().st_mode)
        assert mode == 0o3730, f"{rel}/ mode = {oct(mode)}, want 0o3730"










def test_render_run_script_uses_replace_to_take_over_stale_holder() -> None:
    """NS-505: the supervised gateway must exec ``gateway run --replace``.

    Without ``--replace`` a gateway started OUTSIDE s6 (a stray shell
    ``hermes gateway run``, an agent action, the Open WebUI helper) holds
    the per-HERMES_HOME PID lock; the supervised slot then execs a bare
    ``gateway run``, hits the "Another gateway instance is already
    running" guard, exits non-zero, and s6 restarts it — a restart loop
    that never binds. ``--replace`` makes the supervised gateway reap the
    stale holder and win, so s6 is authoritative for the slot.

    Covers both the default (root HERMES_HOME, no ``-p``) and named-profile
    render paths.
    """
    default_text = S6ServiceManager._render_run_script("default", {})
    # Root profile: bare `hermes gateway run --replace` (no -p flag).
    assert "hermes gateway run --replace" in default_text
    assert "hermes -p default" not in default_text
    # Every exec line that launches the gateway must carry --replace, so
    # neither the non-root nor the privilege-drop branch can spin.
    gateway_execs = [
        line for line in default_text.splitlines()
        if "gateway run" in line
    ]
    assert gateway_execs, "no gateway run exec line rendered"
    assert all("--replace" in line for line in gateway_execs), (
        f"a gateway run line is missing --replace: {gateway_execs}"
    )

    named_text = S6ServiceManager._render_run_script("coder", {})
    named_execs = [
        line for line in named_text.splitlines() if "gateway run" in line
    ]
    assert named_execs
    assert all("--replace" in line for line in named_execs), (
        f"a named-profile gateway run line is missing --replace: {named_execs}"
    )




def test_render_finish_script_does_not_restart_on_clean_exit(tmp_path) -> None:
    """Behavioral: the rendered finish script, executed for each run-exit
    code, must exit 125 (no restart) for clean exit 0 and EX_CONFIG 78,
    and exit 0 (restart) for genuine crashes (#76435 — restart-on-normal-
    exit turned a supervised gateway into a reconnect storm)."""
    import subprocess

    script = tmp_path / "finish"
    script.write_text(S6ServiceManager._render_finish_script())
    script.chmod(0o755)

    def finish_exit(run_exit_code: int) -> int:
        proc = subprocess.run(["sh", str(script), str(run_exit_code)],
                              capture_output=True, check=False)
        return proc.returncode

    assert finish_exit(0) == 125   # clean stop — no restart
    assert finish_exit(78) == 125  # fatal config — no restart
    assert finish_exit(1) == 0     # crash — s6 restarts
    assert finish_exit(137) == 0   # SIGKILL crash — s6 restarts


def test_render_finish_script_records_the_exit_code_and_signal(tmp_path) -> None:
    """Behavioral: s6 hands ``finish`` $1 = run exit code and $2 = the signal that killed the run
    script, and nothing else in the stack ever sees $2. Without this line a SIGBUS (7), a reaper's
    SIGKILL (9) and a ``--replace`` kill are all just the next life's ``exited UNCLEANLY``.

    s6's convention, verified against s6-supervise 2.15 in the container: a signal death passes
    **$1 = 256** (not 0) and $2 = the signal number — which is why the ``$1 = 0`` no-restart rule
    below never parks a crashed slot.

    Both sinks are load-bearing: stderr reaches the container stream (kubelet → Loki, next to that
    ``exited UNCLEANLY`` line), stdout reaches the slot's own s6-log file.
    """
    script = tmp_path / "finish"
    script.write_text(S6ServiceManager._render_finish_script())
    script.chmod(0o755)

    def run_finish(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["sh", str(script), *args], capture_output=True, text=True, check=False)

    # A signal death: s6 passes 256 as the exit code and the signal number.
    killed = run_finish("256", "9")
    assert killed.stdout.strip() == "gateway finish: code=256 signal=9", killed.stdout
    assert killed.stderr.strip() == "gateway finish: code=256 signal=9", killed.stderr
    assert killed.returncode == 0, "a SIGKILL crash must still let s6 restart the slot"

    # SIGBUS, the in-container crash signature this instrumentation exists for.
    busy = run_finish("256", "7")
    assert busy.stderr.strip() == "gateway finish: code=256 signal=7", busy.stderr
    assert busy.returncode == 0

    # A plain non-zero exit keeps both restart semantics and the cause line.
    crashed = run_finish("1", "0")
    assert crashed.stderr.strip() == "gateway finish: code=1 signal=0", crashed.stderr
    assert crashed.returncode == 0

    # EX_CONFIG and clean stops are still no-restart, and still named.
    for code in ("78", "0"):
        parked = run_finish(code, "0")
        assert parked.returncode == 125, f"exit {code} must not be restarted"
        assert parked.stderr.strip() == f"gateway finish: code={code} signal=0", parked.stderr

    # s6 always passes both; a manual invocation must not print a half-empty marker.
    manual = run_finish()
    assert manual.stderr.strip() == "gateway finish: code=0 signal=0", manual.stderr






# ---------------------------------------------------------------------------
# Lifecycle errors — friendly messages, not raw CalledProcessError
# ---------------------------------------------------------------------------










# ---------------------------------------------------------------------------
# S6 stop writes a planned-stop marker (issue #42675)
#
# `hermes gateway stop` inside a container dispatches through
# S6ServiceManager.stop() -> `s6-svc -d`, which SIGTERMs the gateway.
# That SIGTERM is indistinguishable from the one s6/Docker sends on a
# container restart unless we mark the intentional stop first. Without
# the marker, the gateway's shutdown handler can't tell an operator
# stop from a restart kill, and the gateway_state=stopped suppression
# (run.py) would never engage for explicit stops.
#
# The fake below replays what s6 2.15.0.0 (s6-overlay 3.2.3.0, pinned in the
# Dockerfile) actually prints, captured from the real binary:
#   s6-svstat <dir>         -> up (pid 26 pgid 26) 1 seconds
#   s6-svstat -o pid <dir>  -> 26          (-1 when not up)
#   s6-svstat -o up <dir>   -> true|false
#   after s6-svc -d         -> down (signal SIGTERM) 1 seconds, normally up, ready 1 seconds
# ---------------------------------------------------------------------------

_S6_PID = 4242


@pytest.fixture
def real_s6(monkeypatch: pytest.MonkeyPatch):
    """Emulate s6 2.15 ``s6-svstat`` (legacy line and ``-o`` fields) plus ``s6-svc``.

    ``state["up"]`` toggles the supervised process; ``state["svstat"]`` may be set
    to a ``(returncode, stdout)`` override or an exception to raise.
    """
    _sp = subprocess
    state: dict = {"up": True, "svstat": None, "calls": []}

    def _fake(cmd, **kw):
        seq = list(cmd)
        name = seq[0].rsplit("/", 1)[-1]
        state["calls"].append([name, *seq[1:]])
        if name != "s6-svstat":
            return _sp.CompletedProcess(cmd, 0, "", "")
        override = state["svstat"]
        if isinstance(override, BaseException):
            raise override
        if override is not None:
            rc, out = override
            return _sp.CompletedProcess(cmd, rc, out, "")
        up = state["up"]
        if "-o" in seq:
            fields = seq[seq.index("-o") + 1].split(",")
            table = {
                "up": "true" if up else "false",
                "pid": str(_S6_PID) if up else "-1",
                "pgid": str(_S6_PID) if up else "-1",
                "exitcode": "-1" if up else "0",
            }
            assert all(f in table for f in fields), f"unknown s6-svstat field in {fields}"
            return _sp.CompletedProcess(cmd, 0, " ".join(table[f] for f in fields) + "\n", "")
        line = (
            f"up (pid {_S6_PID} pgid {_S6_PID}) 5 seconds\n"
            if up
            else "down (signal SIGTERM) 1 seconds, normally up, ready 1 seconds\n"
        )
        return _sp.CompletedProcess(cmd, 0, line, "")

    monkeypatch.setattr("subprocess.run", _fake)
    return state


@pytest.fixture
def marker_calls(monkeypatch: pytest.MonkeyPatch):
    marked: list[int] = []
    monkeypatch.setattr(
        "gateway.status.write_planned_stop_marker", lambda pid: marked.append(pid) or True
    )
    return marked


def _svc_down_issued(state) -> bool:
    return any(c[:2] == ["s6-svc", "-d"] for c in state["calls"])


def test_s6_stop_writes_planned_stop_marker_for_supervised_pid(
    s6_scandir, real_s6, marker_calls
) -> None:
    (s6_scandir / "gateway-coder").mkdir()
    mgr = S6ServiceManager(scandir=s6_scandir)

    mgr.stop("gateway-coder")

    assert marker_calls == [_S6_PID]
    assert _svc_down_issued(real_s6)
    svc_idx = next(i for i, c in enumerate(real_s6["calls"]) if c[:2] == ["s6-svc", "-d"])
    assert any(c[0] == "s6-svstat" for c in real_s6["calls"][:svc_idx])


def test_s6_stop_when_down_writes_no_marker_but_still_stops(
    s6_scandir, real_s6, marker_calls
) -> None:
    (s6_scandir / "gateway-coder").mkdir()
    real_s6["up"] = False

    S6ServiceManager(scandir=s6_scandir).stop("gateway-coder")

    assert marker_calls == []
    assert _svc_down_issued(real_s6)


def test_s6_stop_marker_write_failure_still_stops(
    s6_scandir, real_s6, monkeypatch: pytest.MonkeyPatch
) -> None:
    (s6_scandir / "gateway-coder").mkdir()
    attempted: list[int] = []

    def _boom(pid):
        attempted.append(pid)
        raise OSError("disk gone")

    monkeypatch.setattr("gateway.status.write_planned_stop_marker", _boom)

    S6ServiceManager(scandir=s6_scandir).stop("gateway-coder")

    assert attempted == [_S6_PID]
    assert _svc_down_issued(real_s6)


def test_s6_supervised_pid_reads_up_pid(s6_scandir, real_s6) -> None:
    mgr = S6ServiceManager(scandir=s6_scandir)
    assert mgr._supervised_pid("gateway-coder") == _S6_PID
    real_s6["up"] = False
    assert mgr._supervised_pid("gateway-coder") is None


@pytest.mark.parametrize(
    "svstat",
    [
        (1, "s6-svstat: fatal: unable to read status\n"),
        (0, "garbage\n"),
        (0, ""),
        (0, "4242 17\n"),
        (0, "0\n"),
        FileNotFoundError("/command/s6-svstat"),
        subprocess.TimeoutExpired("s6-svstat", 5),
    ],
)
def test_s6_supervised_pid_none_on_unusable_svstat(s6_scandir, real_s6, svstat) -> None:
    real_s6["svstat"] = svstat
    assert S6ServiceManager(scandir=s6_scandir)._supervised_pid("gateway-coder") is None


def test_s6_is_running_follows_svstat_up_field(s6_scandir, real_s6) -> None:
    mgr = S6ServiceManager(scandir=s6_scandir)
    assert mgr.is_running("gateway-coder") is True
    real_s6["up"] = False
    assert mgr.is_running("gateway-coder") is False
    real_s6["svstat"] = (1, "")
    assert mgr.is_running("gateway-coder") is False


def _log_run_setup_fragment(rendered: str) -> str:
    """Keep mkdir/rm setup from ``_render_log_run``; stop before ``s6-log``."""
    keep: list[str] = []
    for line in rendered.splitlines(keepends=True):
        if line.startswith("#!/") or "shellcheck" in line:
            continue
        if "s6-log" in line:
            break
        keep.append(line)
    return "#!/bin/sh\n" + "".join(keep)


@pytest.mark.platforms("linux")
def test_s6_log_run_creates_leaf_as_hermes_without_chown(
    s6_scandir, fake_subprocess_run,
) -> None:
    """log/run must not root-chown/unlink volume paths; create leaf as hermes.

    #45258 parent ownership is stage2's job (``logs/gateways`` seeded as
    hermes). Restartable log/run must not pathname-chown or pathname-rm a
    hermes-writable tree from root — that is a symlink TOCTOU hole.
    """
    mgr = S6ServiceManager(scandir=s6_scandir)
    mgr.register_profile_gateway("coder")

    log_text = (s6_scandir / "gateway-coder" / "log" / "run").read_text()

    assert not any(line.lstrip().startswith("chown ") for line in log_text.splitlines()), (
        "restartable log/run must not invoke chown on hermes-writable paths; "
        f"saw: {log_text!r}"
    )
    assert 's6-setuidgid hermes mkdir -p "$log_dir"' in log_text
    assert 's6-setuidgid hermes rm -f "$log_dir/lock"' in log_text
    assert 'else\n  mkdir -p "$log_dir"\n  rm -f "$log_dir/lock"\nfi\n' in log_text
    # Lock cleanup must not remain a bare root-context pathname op after fi.
    after_fi = log_text.split("fi\n", 1)[-1]
    assert 'rm -f "$log_dir/lock"' not in after_fi

    mkdir_as_hermes_idx = log_text.index('s6-setuidgid hermes mkdir -p "$log_dir"')
    rm_as_hermes_idx = log_text.index('s6-setuidgid hermes rm -f "$log_dir/lock"')
    exec_idx = log_text.index("s6-log 1 ")
    assert mkdir_as_hermes_idx < rm_as_hermes_idx < exec_idx

    # Runtime path expansion, never a baked-in absolute path.
    assert '/opt/data/logs/gateways"' not in log_text


def test_s6_log_run_never_invokes_chown_with_symlinked_log_dir(tmp_path) -> None:
    """Symlinked ``$log_dir`` must not redirect root chown/rm to the referent."""
    import os
    import stat
    import subprocess
    import threading
    import time

    import pytest

    if os.name == "nt":
        pytest.skip("POSIX symlink + /bin/sh required")

    hermes_home = tmp_path / "hermes"
    gateways = hermes_home / "logs" / "gateways"
    gateways.mkdir(parents=True)
    leaf = gateways / "coder"
    leaf.mkdir()

    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "marker").write_text("keep", encoding="utf-8")
    (victim / "lock").write_text("keep-lock", encoding="utf-8")
    before = victim.stat()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    recorder = tmp_path / "chown_calls.txt"
    (bin_dir / "chown").write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{recorder.as_posix()}"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    # Pretend we are root so the script takes the s6-setuidgid setup path.
    # Mark the drop so fake rm can refuse unlink outside HERMES_HOME the way
    # a real hermes uid cannot delete a foreign root-owned lock.
    (bin_dir / "id").write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-u" ]; then echo 0; exit 0; fi\n'
        "exit 1\n",
        encoding="utf-8",
    )
    (bin_dir / "s6-setuidgid").write_text(
        "#!/bin/sh\n"
        "shift\n"
        'HERMES_TEST_DROPPED=1 exec "$@"\n',
        encoding="utf-8",
    )
    real_rm = "/bin/rm"
    (bin_dir / "rm").write_text(
        "#!/bin/sh\n"
        # Privilege-dropped: no-op. Models that hermes cannot unlink a foreign
        # root-owned lock outside the volume; avoids a realpath/rm TOCTOU in
        # the test double itself. Root-context: real rm — a residual bare
        # ``rm -f "$log_dir/lock"`` would delete victim/lock via the symlink.
        'if [ -n "$HERMES_TEST_DROPPED" ]; then\n'
        "  exit 0\n"
        "fi\n"
        f'exec {real_rm} "$@"\n',
        encoding="utf-8",
    )
    for name in ("chown", "id", "s6-setuidgid", "rm"):
        p = bin_dir / name
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    script_path = tmp_path / "log_run_setup.sh"
    script_path.write_text(
        _log_run_setup_fragment(S6ServiceManager._render_log_run("coder")),
        encoding="utf-8",
    )
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)

    stop = threading.Event()

    def _clear_leaf() -> None:
        if leaf.is_symlink():
            leaf.unlink()
        elif leaf.is_dir():
            leaf.rmdir()
        elif leaf.exists():
            leaf.unlink()

    def _swap_race() -> None:
        # Alternate leaf between a real dir and a symlink to the victim while
        # the setup fragment runs — proves there is no privileged chown/rm
        # window to win, unlike a check-then-use preflight.
        while not stop.is_set():
            try:
                _clear_leaf()
                leaf.symlink_to(victim)
                time.sleep(0.001)
                _clear_leaf()
                leaf.mkdir()
            except OSError:
                pass
            time.sleep(0.001)

    env = os.environ.copy()
    env["HERMES_HOME"] = str(hermes_home)
    env["PATH"] = f"{bin_dir.as_posix()}{os.pathsep}{env.get('PATH', '')}"

    racer = threading.Thread(target=_swap_race, daemon=True)
    racer.start()
    try:
        for _ in range(40):
            proc = subprocess.run(
                ["/bin/sh", str(script_path)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (proc.stdout, proc.stderr)
            assert (victim / "lock").is_file(), "symlinked leaf must not let root unlink victim/lock"
    finally:
        stop.set()
        racer.join(timeout=2)

    assert not recorder.exists() or recorder.read_text(encoding="utf-8").strip() == ""
    after = victim.stat()
    assert after.st_uid == before.st_uid
    assert after.st_gid == before.st_gid
    assert (victim / "marker").read_text(encoding="utf-8") == "keep"
    assert (victim / "lock").read_text(encoding="utf-8") == "keep-lock"


