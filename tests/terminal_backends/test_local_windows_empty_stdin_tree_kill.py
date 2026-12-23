"""LIVE Windows tests for terminal stdin and process-tree teardown.

Two Windows-only failures in the local terminal backend:

* Commands ran with ``stdin=subprocess.DEVNULL``. Windows reports ``NUL`` as a
  character device, so CPython 3.13+ treats ``python -`` as an interactive
  console. Its pyrepl then fails to size the absent console and retries
  forever at 100% CPU, so the command never ends.
* ``_kill_process_windows`` falls back to ``proc.kill()`` when the identity
  checked ``taskkill /T`` fails. That kills only the shell; its children are
  reparented away and keep running.

Both need the real Windows console and process table, so these tests run only
on Windows against a real Git Bash.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.platforms("windows")

_PY = sys.executable.replace("\\", "/")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    from terminal_backends.local import LocalEnvironment

    return LocalEnvironment(cwd=str(tmp_path), timeout=30)


def test_stdin_is_empty_and_not_a_tty(env):
    result = env.execute(
        f'"{_PY}" -c "import sys; print(sys.stdin.isatty(), repr(sys.stdin.read()))"',
        timeout=30,
    )

    assert result["returncode"] == 0
    assert "False ''" in result["output"]


def test_python_dash_reads_eof_instead_of_opening_a_repl(env):
    started = time.monotonic()
    result = env.execute(f'"{_PY}" - ; echo "rc=$?"', timeout=20)

    assert "rc=0" in result["output"]
    assert time.monotonic() - started < 15


def test_kill_fallback_also_ends_the_shells_children(env, monkeypatch):
    psutil = pytest.importorskip("psutil")
    import gateway.status

    def taskkill_fails(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("taskkill", 10)

    monkeypatch.setattr(gateway.status, "terminate_pid", taskkill_fails)
    marker = f"hermes-tree-kill-{time.monotonic_ns()}"
    sleeper = f'"{_PY}" -c "import time; time.sleep(300)" {marker}'

    env.execute(f"{sleeper} & {sleeper}", timeout=4)

    deadline = time.monotonic() + 10
    survivors = []
    while time.monotonic() < deadline:
        survivors = [
            p for p in psutil.process_iter(["cmdline"])
            if marker in " ".join(p.info["cmdline"] or [])
        ]
        if not survivors:
            break
        time.sleep(0.5)
    for proc in survivors:
        proc.kill()

    assert survivors == []
