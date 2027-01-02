"""Regression tests for Termux installed-bundle teardown and tempdir cleanup."""
from __future__ import annotations

import contextlib
import errno
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import psutil
import pytest

from scripts.termux import validate_installed
from tests.waiting import wait_until


def _pid_alive(pid: int, create_time: float | None = None) -> bool:
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        if create_time is not None and abs(proc.create_time() - create_time) > 1.0:
            return False
        return True
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def _kill_if_alive(pid: int, create_time: float | None = None) -> None:
    if not _pid_alive(pid, create_time):
        return
    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
        proc = psutil.Process(pid)
        proc.kill()
        proc.wait(timeout=5)


def _write_detached_log_writer(base: Path) -> Path:
    daemon_script = base / "fake_gateway.py"
    daemon_script.write_text(
        "import json, os, select, sys\n"
        "from pathlib import Path\n"
        "import psutil\n"
        "ready_path = Path(sys.argv[1])\n"
        "logs_dir = Path(sys.argv[2])\n"
        "logs_dir.mkdir(parents=True, exist_ok=True)\n"
        "payload = json.dumps({'pid': os.getpid(), 'create_time': psutil.Process(os.getpid()).create_time()})\n"
        "tmp = ready_path.with_suffix('.tmp')\n"
        "tmp.write_text(payload, encoding='utf-8')\n"
        "os.replace(tmp, ready_path)\n"
        "i = 0\n"
        "while True:\n"
        "    i += 1\n"
        "    (logs_dir / f'tick-{i % 8}.log').write_text(f'{i}\\n', encoding='utf-8')\n"
        "    select.select([], [], [], 0.01)\n",
        encoding="utf-8",
    )
    return daemon_script


def _spawn_reparented_writer(
    base: Path,
    *,
    logs_dir: Path,
    ready_file: Path,
    env: dict[str, str],
    cwd: Path,
) -> dict:
    daemon_script = _write_detached_log_writer(base)
    bootstrap_script = base / "spawn_orphan.py"
    bootstrap_script.write_text(
        "import select, subprocess, sys\n"
        "from pathlib import Path\n"
        "daemon_script, ready_file, logs_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])\n"
        "logs_dir.mkdir(parents=True, exist_ok=True)\n"
        "with (logs_dir / 'gateway-stdio.log').open('ab', buffering=0) as log:\n"
        "    subprocess.Popen(\n"
        "        [sys.executable, daemon_script, str(ready_file), str(logs_dir)],\n"
        "        stdin=subprocess.DEVNULL, stdout=log, stderr=log,\n"
        "        close_fds=True, start_new_session=True,\n"
        "    )\n"
        "while not ready_file.is_file():\n"
        "    select.select([], [], [], 0.01)\n",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(bootstrap_script), str(daemon_script), str(ready_file), str(logs_dir)],
        cwd=cwd, env=env, check=True, timeout=30,
    )
    return json.loads(ready_file.read_text(encoding="utf-8"))


def _write_tui_launcher(base: Path, *, ready_file: Path, emit_ready: bool) -> Path:
    daemon_script = _write_detached_log_writer(base)
    bootstrap_script = base / "fake_bootstrap.py"
    bootstrap_script.write_text(
        "import os, select, subprocess, sys\n"
        "from pathlib import Path\n"
        "daemon_script, ready_file = sys.argv[1], Path(sys.argv[2])\n"
        "logs_dir = Path(os.environ['HERMES_HOME']) / 'logs'\n"
        "logs_dir.mkdir(parents=True, exist_ok=True)\n"
        "with (logs_dir / 'gateway-stdio.log').open('ab', buffering=0) as log:\n"
        "    subprocess.Popen(\n"
        "        [sys.executable, daemon_script, str(ready_file), str(logs_dir)],\n"
        "        stdin=subprocess.DEVNULL, stdout=log, stderr=log,\n"
        "        close_fds=True, start_new_session=True,\n"
        "    )\n"
        "while not ready_file.is_file():\n"
        "    select.select([], [], [], 0.01)\n",
        encoding="utf-8",
    )
    launcher_py = base / "fake_tui.py"
    tail = (
        "print('Setup Required\\n/model', flush=True)\n"
        "select.select([], [], [], 120)\n"
        if emit_ready
        else "print('startup aborted', flush=True)\nraise SystemExit(1)\n"
    )
    launcher_py.write_text(
        "import select, subprocess, sys\n"
        f"subprocess.run([sys.executable, {str(bootstrap_script)!r}, {str(daemon_script)!r}, {str(ready_file)!r}], check=True)\n"
        + tail,
        encoding="utf-8",
    )
    launcher = base / "hermes"
    launcher.write_text(
        "#!/bin/sh\n"
        f"exec {shlex.quote(sys.executable)} {shlex.quote(str(launcher_py))} \"$@\"\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return launcher


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_tui_smoke_reaps_reparented_detached_log_writer_before_return(tmp_path):
    proof_home = tmp_path / "proof-home"
    proof_home.mkdir()
    scripts_dir = tmp_path / "bin"
    scripts_dir.mkdir()
    ready_file = tmp_path / "daemon.json"
    launcher = _write_tui_launcher(scripts_dir, ready_file=ready_file, emit_ready=True)
    env = {
        **os.environ,
        "HOME": str(proof_home),
        "HERMES_HOME": str(proof_home / "state"),
        "PYTHONPYCACHEPREFIX": str(proof_home / "pycache"),
    }
    record: dict | None = None
    try:
        validate_installed.tui_smoke(launcher, env, proof_home)
        record = json.loads(ready_file.read_text(encoding="utf-8"))
        assert not _pid_alive(record["pid"], record["create_time"]), (
            f"reparented detached log writer PID {record['pid']} survived tui_smoke"
        )
        shutil.rmtree(proof_home)
        assert not proof_home.exists()
    finally:
        if record is None and ready_file.is_file():
            record = json.loads(ready_file.read_text(encoding="utf-8"))
        if record is not None:
            _kill_if_alive(record["pid"], record["create_time"])


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_tui_smoke_reaps_reparented_log_writer_even_when_tui_exits_before_ready(tmp_path):
    proof_home = tmp_path / "proof-home"
    proof_home.mkdir()
    scripts_dir = tmp_path / "bin"
    scripts_dir.mkdir()
    ready_file = tmp_path / "daemon.json"
    launcher = _write_tui_launcher(scripts_dir, ready_file=ready_file, emit_ready=False)
    env = {
        **os.environ,
        "HOME": str(proof_home),
        "HERMES_HOME": str(proof_home / "state"),
        "PYTHONPYCACHEPREFIX": str(proof_home / "pycache"),
    }
    record: dict | None = None
    try:
        with pytest.raises(RuntimeError, match="TUI never reached its real setup screen"):
            validate_installed.tui_smoke(launcher, env, proof_home)
        record = json.loads(ready_file.read_text(encoding="utf-8"))
        assert not _pid_alive(record["pid"], record["create_time"]), (
            f"reparented detached log writer PID {record['pid']} survived failed tui_smoke"
        )
    finally:
        if record is None and ready_file.is_file():
            record = json.loads(ready_file.read_text(encoding="utf-8"))
        if record is not None:
            _kill_if_alive(record["pid"], record["create_time"])


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_tui_smoke_reaps_reparented_writer_behind_symlinked_home(tmp_path):
    real_home = tmp_path / "real-proof-home"
    real_home.mkdir()
    linked_home = tmp_path / "linked-proof-home"
    linked_home.symlink_to(real_home)
    scripts_dir = tmp_path / "bin"
    scripts_dir.mkdir()
    ready_file = tmp_path / "daemon.json"
    launcher = _write_tui_launcher(scripts_dir, ready_file=ready_file, emit_ready=True)
    env = {
        **os.environ,
        "HOME": str(linked_home),
        "HERMES_HOME": str(linked_home / "state"),
        "PYTHONPYCACHEPREFIX": str(linked_home / "pycache"),
    }
    record: dict | None = None
    try:
        validate_installed.tui_smoke(launcher, env, linked_home)
        record = json.loads(ready_file.read_text(encoding="utf-8"))
        assert not _pid_alive(record["pid"], record["create_time"])
    finally:
        if record is None and ready_file.is_file():
            record = json.loads(ready_file.read_text(encoding="utf-8"))
        if record is not None:
            _kill_if_alive(record["pid"], record["create_time"])


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_stop_home_processes_reaps_open_log_writer_and_leaves_unrelated_sibling_alive(tmp_path):
    proof_home = tmp_path / "proof-home"
    proof_home.mkdir()
    unrelated_home = tmp_path / "unrelated-home"
    unrelated_home.mkdir()
    scripts_dir = tmp_path / "bin"
    scripts_dir.mkdir()
    unrelated_env = {
        **os.environ,
        "HOME": str(unrelated_home),
        "HERMES_HOME": str(unrelated_home / "state"),
        "PYTHONPYCACHEPREFIX": str(unrelated_home / "pycache"),
    }
    writer_record = _spawn_reparented_writer(
        scripts_dir,
        logs_dir=proof_home / "state" / "logs",
        ready_file=tmp_path / "writer.json",
        env=unrelated_env,
        cwd=unrelated_home,
    )
    sibling = subprocess.Popen(
        [sys.executable, "-c", "import select; print('ok', flush=True); select.select([], [], [], 120)"],
        stdout=subprocess.PIPE, text=True, cwd=unrelated_home, env=unrelated_env, start_new_session=True,
    )
    assert sibling.stdout is not None and sibling.stdout.readline().strip() == "ok"
    try:
        validate_installed.stop_home_processes(proof_home)
        assert not _pid_alive(writer_record["pid"], writer_record["create_time"])
        assert sibling.poll() is None and _pid_alive(sibling.pid)
    finally:
        _kill_if_alive(writer_record["pid"], writer_record["create_time"])
        if sibling.poll() is None:
            sibling.kill()
            sibling.wait(timeout=5)
        if sibling.stdout is not None:
            sibling.stdout.close()


@pytest.mark.platforms("posix")
def test_stop_home_processes_reaps_gateway_pid_record_fallback(tmp_path, monkeypatch):
    proof_home = tmp_path / "proof-home"
    state_dir = proof_home / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "gateway.pid").write_text("{}", encoding="utf-8")
    unrelated_home = tmp_path / "other"
    unrelated_home.mkdir()
    unrelated_env = {
        **os.environ,
        "HOME": str(unrelated_home),
        "HERMES_HOME": str(unrelated_home / "state"),
        "PYTHONPYCACHEPREFIX": str(unrelated_home / "pycache"),
    }
    daemon = subprocess.Popen(
        [sys.executable, "-c", "import select; print('ready', flush=True); select.select([], [], [], 120)"],
        stdout=subprocess.PIPE, text=True, cwd=unrelated_home, env=unrelated_env, start_new_session=True,
    )
    assert daemon.stdout is not None and daemon.stdout.readline().strip() == "ready"
    monkeypatch.setattr(validate_installed, "_process_uses_home", lambda _proc, _prefixes: False)
    monkeypatch.setattr(
        "gateway.status.live_gateway_pid_for_home",
        lambda candidate: daemon.pid if Path(candidate).resolve() == state_dir.resolve() else None,
    )
    try:
        validate_installed.stop_home_processes(proof_home)
        wait_until(lambda: not _pid_alive(daemon.pid), timeout=5.0, what="gateway fallback child exited")
    finally:
        if daemon.poll() is None:
            daemon.kill()
        daemon.wait(timeout=5)
        if daemon.stdout is not None:
            daemon.stdout.close()


@pytest.mark.platforms("posix")
def test_remove_proof_home_retries_transient_enotempty_and_preserves_non_transient_errors(tmp_path, monkeypatch):
    retry_home = tmp_path / "retry-home"
    (retry_home / "state" / "logs").mkdir(parents=True)
    (retry_home / "state" / "logs" / "gateway.log").write_text("line\n", encoding="utf-8")

    real_rmtree = shutil.rmtree
    attempts = 0

    def flaky_rmtree(path, *args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(Path(path) / "state" / "logs"))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(validate_installed.shutil, "rmtree", flaky_rmtree)
    validate_installed.remove_proof_home(retry_home, timeout=5.0)
    assert attempts == 2
    assert not retry_home.exists()

    denied_home = tmp_path / "denied-home"
    denied_home.mkdir()
    denied_attempts = 0

    def denied_rmtree(path, *args, **kwargs):
        nonlocal denied_attempts
        denied_attempts += 1
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(validate_installed.shutil, "rmtree", denied_rmtree)
    with pytest.raises(PermissionError):
        validate_installed.remove_proof_home(denied_home, timeout=5.0)
    assert denied_attempts == 1


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_proof_home_dir_cleans_up_reparented_writer_and_never_masks_validation_failure(tmp_path, monkeypatch):
    scripts_dir = tmp_path / "bin"
    scripts_dir.mkdir()
    ready_file = tmp_path / "proof-writer.json"
    record: dict | None = None
    try:
        with validate_installed.proof_home_dir(tmp_path) as home:
            env = {
                **os.environ,
                "HOME": str(home),
                "HERMES_HOME": str(home / "state"),
                "PYTHONPYCACHEPREFIX": str(home / "pycache"),
            }
            record = _spawn_reparented_writer(
                scripts_dir,
                logs_dir=home / "state" / "logs",
                ready_file=ready_file,
                env=env,
                cwd=home,
            )
        assert not _pid_alive(record["pid"], record["create_time"])
        assert not home.exists()
    finally:
        if record is not None:
            _kill_if_alive(record["pid"], record["create_time"])

    cleanup_called = False

    def failing_cleanup(_home: Path, *, timeout: float = 10.0) -> None:
        nonlocal cleanup_called
        cleanup_called = True
        raise PermissionError(errno.EACCES, "cleanup blocked")

    monkeypatch.setattr(validate_installed, "remove_proof_home", failing_cleanup)
    leaked_home: Path | None = None
    try:
        with pytest.raises(RuntimeError, match="bundle validation failed"):
            with validate_installed.proof_home_dir(tmp_path) as home:
                leaked_home = home
                raise RuntimeError("bundle validation failed")
        assert cleanup_called
    finally:
        if leaked_home is not None and leaked_home.exists():
            shutil.rmtree(leaked_home)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    "error",
    [psutil.NoSuchProcess(123), psutil.AccessDenied(123), PermissionError("denied"), OSError("unreadable")],
    ids=["no-such-process", "access-denied", "permission-error", "os-error"],
)
def test_stop_child_tree_survives_proc_stat_errors(monkeypatch, error):
    from scripts.termux import validate_installed

    killed = []
    waited = []

    class DeniedProcess:
        def __init__(self, pid):
            self.pid = pid

        def children(self, recursive=True):
            assert recursive is True
            raise error

    class Child:
        pid = 123

        def poll(self):
            return None

        def wait(self, timeout=None):
            waited.append(timeout)

    monkeypatch.setattr(psutil, "Process", DeniedProcess)
    monkeypatch.setattr(
        "agent.deadline.kill_process_tree",
        lambda pid: killed.append(pid) or True,
    )
    validate_installed.stop_child_tree(Child())
    assert killed == [123]
    assert waited == [10]


@pytest.mark.platforms("posix")
def test_excluded_pids_walks_proc_ppid_without_psutil_parents(monkeypatch):
    from scripts.termux import validate_installed

    parent = 930001
    grandparent = 930002
    chain = {os.getpid(): parent, parent: grandparent, grandparent: 1, 1: 0}
    monkeypatch.setattr(validate_installed, "_read_proc_ppid", lambda pid: chain.get(pid))
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda *args, **kwargs: pytest.fail("parents() must not be used for exclusion"),
    )
    excluded = validate_installed._excluded_pids()
    assert parent in excluded
    assert grandparent in excluded
    assert 1 in excluded
    assert os.getpid() in excluded


def test_read_proc_ppid_parses_status_and_ignores_missing(tmp_path):
    from scripts.termux import validate_installed

    status_dir = tmp_path / "123"
    status_dir.mkdir()
    (status_dir / "status").write_text("Name:\tpython\nPPid:\t456\n", encoding="utf-8")
    assert validate_installed._read_proc_ppid(123, proc_root=tmp_path) == 456
    assert validate_installed._read_proc_ppid(999, proc_root=tmp_path) is None
    (status_dir / "status").write_text("Name:\tpython\nPPid:\tbad\n", encoding="utf-8")
    assert validate_installed._read_proc_ppid(123, proc_root=tmp_path) is None


@pytest.mark.platforms("posix")
def test_build_validation_env_disables_lazy_installs_and_isolates_home(tmp_path):
    prefix = tmp_path / "data" / "data" / "com.termux" / "files" / "usr"
    root = prefix / "lib" / "hermes-agent"
    home = prefix / "tmp" / "hermes-install-proof-test"
    env = validate_installed.build_validation_env(prefix, root, home)
    assert env["HERMES_DISABLE_LAZY_INSTALLS"] == "1"
    assert env["HOME"] == str(home)
    assert env["HERMES_HOME"] == str(home / "state")
    assert env["PYTHONPYCACHEPREFIX"] == str(home / "pycache")
    assert env["HERMES_RUNTIME_DIR"] == str(root / "tools")
