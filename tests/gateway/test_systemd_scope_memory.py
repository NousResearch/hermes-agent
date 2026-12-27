"""A gateway worker may use the machine's RAM, and dies before the gateway when the host runs out."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agent.secret_scope import reset_secret_scope, set_secret_scope
from gateway import systemd_scope

GIB = 1024**3


@pytest.mark.platforms("linux")
def test_worker_limit_scales_with_ram_and_respects_enclosing_limits(monkeypatch):
    """The bound follows the host, never drops below the old one, and yields to a finite limit on
    any ancestor cgroup and to a limit the user set, in a multiplexed profile's ``.env`` too."""
    files: dict[str, str] = {}

    def read_text(self, *_args, **_kwargs):
        if str(self) not in files:
            raise OSError("unreadable")
        return files[str(self)]

    ram = 0
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(systemd_scope.os, "sysconf", lambda name: 4096 if name == "SC_PAGE_SIZE" else ram // 4096)
    monkeypatch.delenv("TERMINAL_LOCAL_MEMORY_MAX_MB", raising=False)

    # Cgroup information unreadable: still bounded by the machine.
    for size in (1, 2, 4, 8, 16, 64, 128):
        ram = size * GIB
        limit = systemd_scope._worker_memory_max_bytes()
        assert min(4 * GIB, ram // 2) <= limit < ram
    assert limit == pytest.approx(128 * GIB * 0.9, abs=4096)

    files["/proc/self/cgroup"] = "0::/a.slice/gateway.service\n"
    files["/sys/fs/cgroup/a.slice/gateway.service/memory.max"] = "max\n"
    files["/sys/fs/cgroup/a.slice/memory.max"] = f"{12 * GIB}\n"
    assert systemd_scope._worker_memory_max_bytes() == 12 * GIB

    token = set_secret_scope({"TERMINAL_LOCAL_MEMORY_MAX_MB": "6144"})
    try:
        assert systemd_scope._worker_memory_max_bytes() == 6 * GIB
    finally:
        reset_secret_scope(token)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("choom", ["works", "refused", "missing"])
def test_scoped_command_is_preferred_oom_victim_and_always_runs(monkeypatch, tmp_path, choom):
    """The built argv really raises the child's score, leaves command and exit code alone, and still
    runs the command where the score cannot be raised. ``systemd-run`` is an exec-in-place stand-in."""
    real_choom = shutil.which("choom")
    if choom == "works" and real_choom is None:
        pytest.skip("util-linux choom is not installed")

    def script(name, body):
        (tmp_path / name).write_text("#!/bin/sh\n" + body, encoding="utf-8")
        (tmp_path / name).chmod(0o755)

    script("systemd-run", 'while [ "$1" != -- ]; do shift; done; shift; exec "$@"\n')
    if choom == "works":
        (tmp_path / "choom").symlink_to(str(real_choom))
    elif choom == "refused":
        script("choom", 'echo "choom: failed to set score adjust value: Permission denied" >&2; exit 1\n')
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(systemd_scope, "_SYSTEMD_SCOPE_AVAILABLE", None)
    monkeypatch.setattr(systemd_scope, "_OOM_PREFERENCE_PREFIX", [], raising=False)

    assert systemd_scope._systemd_run_user_scope_available() is True
    literal = "a b 'q' \"d\" $HOME $$ ${X}\nline2"
    argv = systemd_scope._build_systemd_scope_argv(
        ["/bin/sh", "-c", 'read -r n </proc/self/oom_score_adj; echo "$n"; printf %s "$1"; exit 3', "sh", literal],
        unit_suffix="t")
    result = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=30,
                            stdin=subprocess.DEVNULL, check=False)
    score, _, echoed = result.stdout.partition("\n")
    inherited = Path(f"/proc/{os.getpid()}/oom_score_adj").read_text(encoding="utf-8").strip()
    assert (result.returncode, echoed) == (3, literal)
    assert score == ("1000" if choom == "works" else inherited)

    # A server started from such a command goes back to a service's score.
    server = systemd_scope._build_systemd_scope_argv(
        [sys.executable, "-c", "from gateway.run_bootstrap import _start_gateway_own_process_env as start\n"
                               "start(); print(open('/proc/self/oom_score_adj').read())"], unit_suffix="s")
    root = str(Path(systemd_scope.__file__).resolve().parents[1])
    served = subprocess.run(server, capture_output=True, text=True, encoding="utf-8", timeout=120,
                            stdin=subprocess.DEVNULL, check=True, env={**os.environ, "PYTHONPATH": root})
    assert served.stdout.strip() == ("200" if "1000" in (score, inherited) else inherited)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("outcome", ["missing", "timeout", "denied", "warning", "other", "malformed"])
def test_worker_signal_needs_oom_evidence_from_its_own_scope(monkeypatch, outcome):
    from cron.scheduler_worker_failure import external_worker_exited_reason

    calls = []

    def journal(args, *, timeout, **kwargs):
        calls.append(args)
        assert args[0] == "journalctl" and "-n1" in args
        assert 0 < timeout <= 1
        assert "--boot" in args and "--since=-30s" in args
        assert args.count("USER_UNIT=hermes-worker-cron-job-exec-1.scope") == 2
        assert "UNIT_RESULT=oom-kill" in args
        if outcome == "missing":
            raise FileNotFoundError
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(args, timeout)
        output = b"other.scope" if outcome == "other" else b""
        if outcome == "malformed":
            output = b"hermes-worker-cron-job-exec-1.scope\n\xff"
        if outcome == "denied":
            output = b"hermes-worker-cron-job-exec-1.scope"
        return subprocess.CompletedProcess(args, int(outcome == "denied"), stdout=output,
                                           stderr=b"Access denied" if outcome == "warning" else b"")

    monkeypatch.setattr(subprocess, "run", journal)
    argv = systemd_scope._systemd_scope_argv(
        "systemd-run", "hermes-worker-cron-job-exec-1", "python", memory_max=False
    )
    ordinary = external_worker_exited_reason(-15)
    assert "status -15" in ordinary and "OOM" not in ordinary
    assert external_worker_exited_reason(-15, argv=["python"]) == ordinary
    assert external_worker_exited_reason(-15, argv=["systemd-run", "--scope", "--user", "--"]) == ordinary
    assert external_worker_exited_reason(1, argv=argv) == external_worker_exited_reason(1)
    assert not calls
    assert external_worker_exited_reason(-15, argv=argv) == ordinary
    assert len(calls) == 1


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("outcome", ["delayed", "empty", "exhausted"])
def test_worker_scope_journal_publication_race(monkeypatch, outcome):
    from types import SimpleNamespace
    from cron.scheduler_worker_failure import external_worker_exited_reason

    now = 0.0
    timeouts = []

    def advance(seconds):
        nonlocal now
        now += seconds

    def journal(args, *, timeout, **kwargs):
        assert 0 < timeout <= 1.0 - now
        timeouts.append(timeout)
        assert len(timeouts) <= 2
        if len(timeouts) == 1:
            advance(1.0 if outcome == "exhausted" else 0.25)
        elif outcome == "delayed" and now > 0.25:
            return subprocess.CompletedProcess(args, 0, stdout=b"worker.scope\n", stderr=b"")
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(systemd_scope, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    monkeypatch.setattr(subprocess, "run", journal)
    argv = systemd_scope._systemd_scope_argv("systemd-run", "worker", "python", memory_max=False)
    reason = external_worker_exited_reason(-15, argv=argv)
    assert ("OOM kill" in reason) == (outcome == "delayed")
    assert "status -15" in reason and "side effects ran is unknown" in reason
    assert len(timeouts) == (1 if outcome == "exhausted" else 2)
    assert now <= 1.0
