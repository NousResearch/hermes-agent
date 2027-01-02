"""The classic CLI's edit-preview snapshot follows the turn's terminal backend.

``_on_tool_start`` runs on the host. Under a non-local backend the model's path names a file
in the sandbox, so the host file at that path must not be read; under the local backend the
path resolves where the file tools write it (the task's cwd), not the process cwd.
"""

from types import SimpleNamespace

import pytest

from tools import terminal_tool


@pytest.fixture
def terminal_state(monkeypatch):
    for name in ("_active_environments", "_last_activity", "_creation_locks", "_task_env_overrides",
                 "_session_cwd", "_container_aliases"):
        monkeypatch.setattr(terminal_tool, name, {})
    return monkeypatch


def _cli(task_id: str | None):
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "cli-session"
    # A one-shot turn runs under its own task id, not the CLI session id.
    cli.agent = SimpleNamespace(_current_task_id=task_id, session_id="cli-session")
    cli._pending_edit_snapshots = {}
    return cli


def test_non_local_backend_takes_no_host_snapshot(terminal_state, tmp_path):
    terminal_state.setenv("TERMINAL_ENV", "docker")
    host_file = tmp_path / "canary.txt"
    host_file.write_text("host canary\n", encoding="utf-8")
    cli = _cli("turn-task")

    cli._on_tool_start("call-1", "write_file", {"path": str(host_file), "content": "new"})

    assert cli._pending_edit_snapshots == {}


def test_local_backend_snapshots_the_file_in_the_turn_task_cwd(terminal_state, tmp_path):
    terminal_state.setenv("TERMINAL_ENV", "local")
    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    work.mkdir()
    elsewhere.mkdir()
    (work / "notes.txt").write_text("task copy\n", encoding="utf-8")
    (elsewhere / "notes.txt").write_text("process cwd copy\n", encoding="utf-8")
    terminal_state.chdir(elsewhere)
    terminal_tool.register_task_env_overrides("turn-task", {"cwd": str(work)})
    cli = _cli("turn-task")

    cli._on_tool_start("call-1", "write_file", {"path": "notes.txt", "content": "new"})

    snapshot = cli._pending_edit_snapshots["call-1"]
    assert list(snapshot.before.values()) == ["task copy\n"]


def test_no_turn_task_id_takes_no_snapshot_rather_than_guessing_one(terminal_state, tmp_path):
    terminal_state.setenv("TERMINAL_ENV", "local")
    host_file = tmp_path / "notes.txt"
    host_file.write_text("host copy\n", encoding="utf-8")
    cli = _cli(None)

    cli._on_tool_start("call-1", "write_file", {"path": str(host_file), "content": "new"})

    assert cli._pending_edit_snapshots == {}
