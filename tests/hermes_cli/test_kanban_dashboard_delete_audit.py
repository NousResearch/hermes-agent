"""Attribution audit log for the kanban dashboard DELETE route (Item 87).

Profile-aware location: ``$HERMES_HOME/logs/kanban-delete.log``. Format: one JSON
object per line, size-capped rotation mirroring ``dashboard-auth.log``.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.kanban_dashboard_delete_audit import log_delete_task


@pytest.fixture
def profile_home(tmp_path, monkeypatch):
    """Redirect $HERMES_HOME and ~ to a tmp dir for the duration of the test."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    return home


def _request(*, client_host="127.0.0.1", user_agent="pytest/1.0"):
    """Minimal stand-in for a FastAPI ``Request``: only ``.client`` and ``.headers`` are read."""
    return SimpleNamespace(
        client=SimpleNamespace(host=client_host) if client_host is not None else None,
        headers={"user-agent": user_agent} if user_agent is not None else {},
    )


def test_log_delete_task_writes_jsonlines(profile_home):
    log_delete_task(_request(), task_id="t_abc123", board="finances", principal="aaron")

    path = profile_home / "logs" / "kanban-delete.log"
    assert path.exists(), f"audit log not created at {path}"
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1

    entry = json.loads(lines[0])
    assert entry["event"] == "dashboard_delete_task"
    assert entry["task_id"] == "t_abc123"
    assert entry["board"] == "finances"
    assert entry["client"] == "127.0.0.1"
    assert entry["user_agent"] == "pytest/1.0"
    assert entry["principal"] == "aaron"
    assert isinstance(entry["pid"], int)
    assert "ts" in entry  # ISO-8601 timestamp


def test_log_delete_task_defaults_board_to_empty_string(profile_home):
    log_delete_task(_request(), task_id="t_1", board=None, principal="aaron")
    entry = json.loads((profile_home / "logs" / "kanban-delete.log").read_text().splitlines()[0])
    assert entry["board"] == ""


def test_log_delete_task_handles_no_client(profile_home):
    """ASGI test transports and some proxies leave ``request.client`` unset."""
    log_delete_task(_request(client_host=None), task_id="t_1", board=None, principal="aaron")
    entry = json.loads((profile_home / "logs" / "kanban-delete.log").read_text().splitlines()[0])
    assert entry["client"] == ""


def test_log_delete_task_bounds_oversized_user_agent(profile_home):
    oversized = "a" * 1000
    log_delete_task(_request(user_agent=oversized), task_id="t_1", board=None, principal="aaron")
    entry = json.loads((profile_home / "logs" / "kanban-delete.log").read_text().splitlines()[0])
    assert len(entry["user_agent"]) <= 256
    assert entry["user_agent"].endswith("...[truncated]")
    assert oversized.startswith(entry["user_agent"].removesuffix("...[truncated]"))


def test_log_delete_task_rotates_when_over_max_bytes(profile_home, monkeypatch):
    """Rotation is bounded: at most ``_BACKUP_COUNT`` ``.N`` files, current log under the cap."""
    import hermes_cli.kanban_dashboard_delete_audit as audit_module

    monkeypatch.setattr(audit_module, "_MAX_BYTES", 2000)
    monkeypatch.setattr(audit_module, "_BACKUP_COUNT", 3)

    for i in range(500):
        log_delete_task(_request(), task_id=f"t_{i}", board=None, principal="aaron")

    logs = profile_home / "logs"
    assert (logs / "kanban-delete.log").exists()
    for i in (1, 2, 3):
        assert (logs / f"kanban-delete.log.{i}").exists()
    assert not (logs / "kanban-delete.log.4").exists()
    assert (logs / "kanban-delete.log").stat().st_size < 2000


def test_log_delete_task_never_raises_on_write_failure(profile_home, monkeypatch):
    """A broken audit log must not break the DELETE route: the write failure is swallowed."""
    import hermes_cli.kanban_dashboard_delete_audit as audit_module

    monkeypatch.setattr(audit_module, "_log_path", lambda: Path("/nonexistent/no/such/dir/x.log"))
    log_delete_task(_request(), task_id="t_1", board=None, principal="aaron")  # must not raise
