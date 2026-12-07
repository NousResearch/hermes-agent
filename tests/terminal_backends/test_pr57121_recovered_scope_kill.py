"""Regression for killing a recovered detached session with a saved scope."""
import json
import subprocess
import sys
from unittest.mock import patch

from terminal_backends.process_registry import ProcessRegistry


def test_recovery_then_kill_stops_saved_scope(tmp_path, monkeypatch):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        start = ProcessRegistry._safe_host_start_time(proc.pid)
        assert start is not None
        checkpoint = tmp_path / "processes.json"
        unit = "hermes-worker-recovery-test.scope"
        checkpoint.write_text(json.dumps([{
            "session_id": "proc_recovery_test", "command": "sleep", "pid": proc.pid,
            "pid_scope": "host", "host_start_time": start, "task_id": "t1",
            "systemd_unit": unit,
        }]))
        monkeypatch.setattr("terminal_backends.process_registry._checkpoint_path", lambda: checkpoint)
        stopped = []
        monkeypatch.setattr("terminal_backends.process_registry._stop_systemd_unit", lambda value: stopped.append(value) or True)
        registry = ProcessRegistry()
        assert registry.recover_from_checkpoint() == 1
        session = registry.get("proc_recovery_test")
        assert session is not None
        assert session.detached and session.process is None and session.systemd_unit == unit
        with patch.object(registry, "_write_checkpoint"):
            result = registry.kill_process(session.id)
        assert result["status"] == "killed", result
        assert stopped == [unit]
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
