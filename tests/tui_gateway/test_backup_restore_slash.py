"""``/backup snapshot restore`` over the TUI RPCs: slash.exec answers the guidance itself.

A "use command.dispatch" refusal made clients retry there, where quick commands win over built-ins, so
a user's ``quick_commands.backup`` ran in place of the guidance.
"""
import sys
import threading
import types

import pytest

from tui_gateway import server

HISTORICAL_REFUSAL = "snapshot restore mutates live config/state; use command.dispatch for /backup snapshot restore"


@pytest.fixture
def quick(tmp_path, monkeypatch):
    """Configure one exec quick command; return a reader for how often its real process ran."""
    monkeypatch.setitem(server._sessions, "sid", {
        "agent": types.SimpleNamespace(), "session_key": "session-key", "history": [],
        "history_lock": threading.Lock(), "history_version": 0, "running": False, "slash_worker": None})

    def no_worker(*_args, **_kwargs):
        raise AssertionError("slash worker spawned")

    monkeypatch.setattr(server, "_SlashWorker", no_worker)
    runs, script = tmp_path / "runs", tmp_path / "quick.py"

    def configure(name, output, code):
        script.write_text(
            f"import sys\nopen({str(runs)!r}, 'a', encoding='utf-8').write('x')\nprint({output!r})\nsys.exit({code})\n",
            encoding="utf-8")
        config = {"quick_commands": {name: {"type": "exec", "command": f'"{sys.executable}" "{script}"'}}}
        monkeypatch.setattr(server, "_load_cfg", lambda: config)
        return lambda: len(runs.read_text(encoding="utf-8")) if runs.exists() else 0

    return configure


def _call(method, **params):
    return server.handle_request({"id": "1", "method": method, "params": {"session_id": "sid", **params}})


@pytest.mark.parametrize("command", [
    "backup snapshot restore latest", "/backup snapshot rewind", "BACKUP  Snapshot  RESTORE x"])
def test_slash_exec_answers_the_guidance_without_running_a_backup_override(quick, command):
    ran = quick("backup", "override ran", 0)

    result = _call("slash.exec", command=command)["result"]

    assert result["type"] == "exec"
    assert result["output"].startswith("/backup snapshot restore is blocked in the TUI")
    assert ran() == 0


def test_direct_dispatch_keeps_the_override_first_and_shares_the_guidance(quick):
    ran = quick("backup", "override ran", 0)
    direct = {"name": "backup", "arg": "snapshot restore latest"}
    assert _call("command.dispatch", **direct)["result"] == {"type": "exec", "output": "override ran"}
    assert ran() == 1

    quick("unrelated", "", 0)
    assert (_call("command.dispatch", **direct)["result"]
            == _call("slash.exec", command="backup snapshot restore latest")["result"])


def test_a_plan_quick_command_can_emit_the_historical_refusal_after_running(quick):
    """Why a client must not retry on this text: slash.exec already ran the command once."""
    ran = quick("plan", HISTORICAL_REFUSAL, 1)

    error = _call("slash.exec", command="plan snapshot restore latest")["error"]

    assert (error["code"], error["message"]) == (4018, HISTORICAL_REFUSAL)
    assert ran() == 1
