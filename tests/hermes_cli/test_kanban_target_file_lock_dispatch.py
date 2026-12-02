"""Integration tests: the dispatcher actually holds cards back.

The unit tests in ``test_kanban_target_file_lock.py`` prove the comparison
module. They cannot prove it is *wired in* — a correct module nobody calls looks
exactly like a passing test suite. These drive a real ``dispatch_once`` tick
against a real ``kanban.db`` and assert on what spawned.

``create_task`` only accepts ``initial_status`` of ``blocked``/``running``, so
cards meant to sit in ``ready`` are created running and moved, matching what the
other dispatch tests in this directory do.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home, all_assignees_spawnable):
    with kbc.connect() as c:
        yield c


class SpawnLog:
    """Records which cards the dispatcher tried to start, without starting them."""

    def __init__(self):
        self.called: list[str] = []

    def __call__(self, task, workspace_path, board=None):
        self.called.append(getattr(task, "id", str(task)))
        return 900000 + len(self.called)


def _card(conn, *, title, body, status, assignee="w", priority=0):
    """Create a card in an explicit status.

    ``create_task(initial_status="running")`` does NOT leave the row in
    ``running``: with no worker behind it the row lands in ``ready`` (observed,
    and it is what makes the dispatcher claim it). So the status is always
    written explicitly, and a genuinely ``running`` card also gets a live
    ``worker_pid`` so the orphan reconciler leaves it alone.
    """
    task_id = kb.create_task(
        conn, title=title, body=body, assignee=assignee,
        priority=priority, initial_status="running",
    )
    conn.execute(
        "UPDATE tasks SET status = ?, worker_pid = ? WHERE id = ?",
        (status, os.getpid() if status == "running" else None, task_id),
    )
    conn.commit()
    return task_id


def _tick(conn, spawn, **kwargs):
    return kbd.dispatch_once(
        conn, spawn_fn=spawn, max_spawn=10, reconcile_orphans=False, **kwargs
    )


def test_ready_card_waits_while_a_running_card_holds_its_file(conn):
    """The whole point: no two workers on one file."""
    blocker = _card(
        conn, title="edits the pdf writer", body="Target-file: src/Core/Pdf.cs",
        status="running",
    )
    waiter = _card(
        conn, title="also edits the pdf writer", body="Target-file: src/Core/Pdf.cs",
        status="ready",
    )

    spawn = SpawnLog()
    result = _tick(conn, spawn)

    assert spawn.called == [], "the blocked card must not start a worker"
    assert result.skipped_target_locked == [(waiter, blocker, "src/Core/Pdf.cs")]
    assert result.spawned == []
    # The card is untouched: still ready, not failed, not blocked.
    task = kb.get_task(conn, waiter)
    assert task is not None and task.status == "ready"


def test_ready_card_on_an_unrelated_file_still_dispatches(conn):
    """The lock must not become a global mutex."""
    _card(
        conn, title="pdf writer", body="Target-file: src/Core/Pdf.cs",
        status="running",
    )
    free = _card(
        conn, title="csv writer", body="Target-file: src/Core/Csv.cs",
        status="ready",
    )

    spawn = SpawnLog()
    result = _tick(conn, spawn)

    assert spawn.called == [free]
    assert result.skipped_target_locked == []


def test_undeclared_cards_are_never_held(conn):
    """A card with no Target-file line keeps the old behaviour exactly."""
    _card(
        conn, title="declares a file", body="Target-file: src/Core/Pdf.cs",
        status="running",
    )
    plain = _card(
        conn, title="mentions the file in prose only",
        body="We should look at src/Core/Pdf.cs sometime.",
        status="ready",
    )

    spawn = SpawnLog()
    result = _tick(conn, spawn)

    assert spawn.called == [plain]
    assert result.skipped_target_locked == []


def test_two_ready_cards_on_one_file_do_not_both_start_in_the_same_tick(conn):
    """Neither is running yet, so only the post-spawn hold can catch this."""
    first = _card(
        conn, title="first", body="Target-file: src/Core/Pdf.cs",
        status="ready", priority=5,
    )
    second = _card(
        conn, title="second", body="Target-file: src/Core/Pdf.cs",
        status="ready", priority=1,
    )

    spawn = SpawnLog()
    result = _tick(conn, spawn)

    assert spawn.called == [first], "only the higher-priority card may start"
    assert [row[0] for row in result.skipped_target_locked] == [second]
    assert result.skipped_target_locked[0][1] == first


def test_lock_is_released_when_the_blocker_finishes(conn):
    """A finished card must not keep the file locked forever."""
    blocker = _card(
        conn, title="done already", body="Target-file: src/Core/Pdf.cs",
        status="done",
    )
    waiter = _card(
        conn, title="waits its turn", body="Target-file: src/Core/Pdf.cs",
        status="ready",
    )
    assert blocker != waiter

    spawn = SpawnLog()
    result = _tick(conn, spawn)

    assert spawn.called == [waiter]
    assert result.skipped_target_locked == []


def test_suppression_reason_is_reported_by_the_tick_summary(conn):
    """Silent is the failure mode: the count must reach describe_suppression."""
    _card(
        conn, title="holder", body="Target-file: src/A.cs", status="running",
    )
    _card(
        conn, title="waiter", body="Target-file: src/A.cs", status="ready",
    )

    result = _tick(conn, SpawnLog())
    summary = kbd.describe_suppression([result])

    assert "skipped_target_locked=1" in summary


# --------------------------------------------------------------------------
# operator surfaces: a deferral nobody can see is a deferral nobody can trust
# --------------------------------------------------------------------------

def _synthetic(monkeypatch, held):
    """Make the next CLI dispatch report exactly the deferral under test.

    Patch ``dispatch_once`` on the module object ``kanban_ops`` actually holds,
    not on this file's import: another test's fixture drops every ``hermes_cli``
    module from ``sys.modules`` without restoring it, so ``kanban_ops`` gets
    re-imported and binds a *newer* ``kanban_db_dispatch`` than the one imported
    at the top of this file. Patching that stale object leaves the call site
    untouched, and the CLI then prints a real (empty) dispatch instead of the
    synthetic deferral.
    """
    from hermes_cli import kanban_ops

    live_kbd = sys.modules[kanban_ops.kbd.__name__]
    result = live_kbd.DispatchResult()
    result.skipped_target_locked = list(held)
    monkeypatch.setattr(live_kbd, "dispatch_once", lambda *a, **k: result)
    return kanban_ops


def test_cli_dispatch_names_the_deferral_and_its_blocker(monkeypatch, capsys, kanban_home):
    """The one-shot CLI must say why a card did not start."""
    import argparse

    kanban_ops = _synthetic(
        monkeypatch, [("t_waiter", "t_holder", "src/Core/Pdf.cs")]
    )
    rc = kanban_ops._cmd_dispatch(argparse.Namespace(dry_run=True, json=False))

    out = capsys.readouterr().out
    assert rc == 0
    assert "Deferred (target file src/Core/Pdf.cs is held by t_holder): t_waiter" in out


def test_cli_json_output_carries_the_deferral(monkeypatch, capsys, kanban_home):
    """Machine consumers need it too, or dashboards show a stalled queue."""
    import argparse
    import json

    kanban_ops = _synthetic(monkeypatch, [("t_waiter", "t_holder", "src/A.cs")])
    kanban_ops._cmd_dispatch(argparse.Namespace(dry_run=True, json=True))

    payload = json.loads(capsys.readouterr().out)
    assert payload["skipped_target_locked"] == [["t_waiter", "t_holder", "src/A.cs"]]
