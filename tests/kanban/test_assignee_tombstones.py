"""Retired assignees leave the pickable registry without losing their history.

Two names (`alice`, `router`) hold task rows but have no profile on disk, so
the dispatcher cannot ever spawn them and a card routed there dies silently.
`state/assignee-tombstones.json` retires such names from
`kanban_db.known_assignees`; the task rows themselves are untouched.

The registry stays honest in both directions: an on-disk profile is never
hidden by a tombstone (recreating the profile brings the name back), and a
ghost that is not tombstoned still appears so a NEW ghost cannot hide.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated Hermes root with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _add_profile(home: Path, name: str) -> None:
    profile = home / "profiles" / name
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(f"name: {name}\n", encoding="utf-8")


def _tombstone(home: Path, reasons: dict[str, str]) -> None:
    state = home / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "assignee-tombstones.json").write_text(
        json.dumps(reasons), encoding="utf-8"
    )


def _done_task(assignee: str) -> str:
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title=f"historical {assignee} card", assignee=assignee)
        assert kb.complete_task(conn, task_id, result="done before retirement")
    return task_id


def _entries() -> dict[str, dict]:
    with kbc.connect() as conn:
        return {entry["name"]: entry for entry in kb.known_assignees(conn)}


def test_tombstoned_ghost_with_a_done_task_is_absent(kanban_home):
    task_id = _done_task("ghost-a")
    assert _entries()["ghost-a"]["counts"] == {"done": 1}

    _tombstone(kanban_home, {"ghost-a": "no profile on disk; history kept in task rows"})

    entries = _entries()
    assert "ghost-a" not in entries
    # Retiring the name must not rewrite history: the row still names it.
    with kbc.connect() as conn:
        row = conn.execute(
            "SELECT assignee, status FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
    assert (row["assignee"], row["status"]) == ("ghost-a", "done")


def test_tombstoned_name_with_a_profile_on_disk_still_appears(kanban_home):
    _add_profile(kanban_home, "revived")
    _tombstone(kanban_home, {"revived": "retired once; the profile came back"})

    entry = _entries()["revived"]
    assert entry["on_disk"] is True


def test_untombstoned_ghost_still_appears(kanban_home):
    _done_task("new-ghost")
    _tombstone(kanban_home, {"ghost-a": "unrelated retirement"})

    entry = _entries()["new-ghost"]
    assert entry["on_disk"] is False
    assert entry["counts"] == {"done": 1}
