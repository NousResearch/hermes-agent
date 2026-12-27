"""PM CLI and worker entrypoints keep UTF-8 status glyphs intact under isolated (-I) runs."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def test_pm_cli_reconfigures_cp1252_streams_to_utf8(monkeypatch):
    """Redirected cp1252 streams must switch to UTF-8 instead of turning ✓/✗ into `?`."""
    from pm import cli, runtime

    stdout_buf = io.BytesIO()
    stderr_buf = io.BytesIO()
    stdout = io.TextIOWrapper(stdout_buf, encoding="cp1252", errors="strict")
    stderr = io.TextIOWrapper(stderr_buf, encoding="cp1252", errors="strict")

    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(runtime, "is_runtime", lambda: True)

    def fake_doctor(_args) -> int:
        print("✓ bws 2.0.0")
        print("✗ chromium: realized bytes do not match recorded digest")
        print("⚠ warning", file=sys.stderr)
        return 0

    monkeypatch.setattr(cli, "cmd_doctor", fake_doctor)

    assert cli.main(["doctor"]) == 0
    stdout.flush()
    stderr.flush()

    assert stdout_buf.getvalue().decode("utf-8").splitlines() == [
        "✓ bws 2.0.0",
        "✗ chromium: realized bytes do not match recorded digest",
    ]
    assert stderr_buf.getvalue().decode("utf-8").splitlines() == ["⚠ warning"]


def test_pm_worker_reconfigures_cp1252_stdio_to_utf8(tmp_path):
    """Isolated (-I) PM workers must reconfigure non-UTF-8 stderr/stdout before printing glyphs."""
    root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(root)!r})
        # Reproduce Windows `-I` redirected pipes (cp1252 strict/backslashreplace) before worker.main().
        sys.stdout.reconfigure(encoding="cp1252", errors="strict")
        sys.stderr.reconfigure(encoding="cp1252", errors="backslashreplace")
        from pm import build_operations, worker

        def probe(cache, ci=False):
            print("⚠ evicted plugin", file=sys.stderr, flush=True)
            print("✓ synced", flush=True)
            return "ok"

        build_operations.prune_cache = probe
        worker.main()
    """)
    request = {
        "id": "utf8-probe",
        "operation": "prune_cache",
        "arguments": {"cache": str(tmp_path)},
        "callbacks": [],
        "packages": [],
        "context": {"repo": str(root), "lockfile": str(root / "pm/lock.json")},
    }
    env = {
        **os.environ,
        "HERMES_HOME": str(tmp_path / "home"),
        "HERMES_RUNTIME_DIR": str(tmp_path / "tools"),
    }
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        input=(json.dumps(request) + "\n").encode("utf-8"),
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    response = json.loads(res.stdout.decode("utf-8"))
    assert response.get("result") == "ok", (response, res.stderr.decode("utf-8", "replace"))
    stderr_lines = res.stderr.decode("utf-8").splitlines()
    assert "⚠ evicted plugin" in stderr_lines
    assert "✓ synced" in stderr_lines


@pytest.mark.platforms("windows")
def test_pm_cli_isolated_windows_pipe_preserves_utf8_glyphs(tmp_path):
    """On Windows, `python -I` ignores PYTHONUTF8/PYTHONIOENCODING and opens pipes as cp1252."""
    root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(root)!r})
        from pm import cli, runtime

        runtime.is_runtime = lambda: True

        def fake_doctor(_args):
            print("✓ bws 2.0.0")
            print("✗ chromium: failed")
            print("⚠ advisory", file=sys.stderr)
            return 0

        cli.cmd_doctor = fake_doctor
        raise SystemExit(cli.main(["doctor"]))
    """)
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "HERMES_HOME": str(tmp_path / "home"),
        "HERMES_RUNTIME_DIR": str(tmp_path / "tools"),
    }
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    assert res.stdout.decode("utf-8").splitlines() == [
        "✓ bws 2.0.0",
        "✗ chromium: failed",
    ]
    assert res.stderr.decode("utf-8").splitlines() == ["⚠ advisory"]


@pytest.mark.platforms("windows")
def test_pm_worker_isolated_windows_pipe_preserves_utf8_stderr(tmp_path):
    """On Windows, isolated (-I) PM workers open pipes in cp1252 unless reconfigured."""
    root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(root)!r})
        from pm import build_operations, worker

        def probe(cache, ci=False):
            print("⚠ evicted plugin", file=sys.stderr, flush=True)
            print("✓ synced", flush=True)
            return "ok"

        build_operations.prune_cache = probe
        worker.main()
    """)
    request = {
        "id": "utf8-win-probe",
        "operation": "prune_cache",
        "arguments": {"cache": str(tmp_path)},
        "callbacks": [],
        "packages": [],
        "context": {"repo": str(root), "lockfile": str(root / "pm/lock.json")},
    }
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "HERMES_HOME": str(tmp_path / "home"),
        "HERMES_RUNTIME_DIR": str(tmp_path / "tools"),
    }
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        input=(json.dumps(request) + "\n").encode("utf-8"),
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    response = json.loads(res.stdout.decode("utf-8"))
    assert response.get("result") == "ok", (response, res.stderr.decode("utf-8", "replace"))
    stderr_lines = res.stderr.decode("utf-8").splitlines()
    assert "⚠ evicted plugin" in stderr_lines
    assert "✓ synced" in stderr_lines
